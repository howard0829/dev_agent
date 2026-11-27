/**
 * DeepAssist Server WebSocket 클라이언트
 *
 * 기능:
 *   - 자동 재연결 (지수 백오프 · **3회 연속 실패하면 중단**, 이후는 사용자의 "재연결"만)
 *   - 메시지 타입별 이벤트 핸들러
 *   - 요청-응답 매칭 (request_id)
 *   - Ping/Pong 하트비트
 */

import * as vscode from 'vscode';
import { EffectiveSettings } from '../util/effective-settings';

// WebSocket 메시지 타입 (서버 deepassist/protocol.py와 동일)
export type MessageType =
    // Client → Server
    | 'user_message' | 'tool_result' | 'stop_request'
    | 'workspace_metadata' | 'session_reset'
    | 'tool_progress'                                              // 장시간 도구 heartbeat
    | 'approval_response'                                          // Plan Mode 사용자 결정
    | 'clarification_response'                                     // AskUser 질문에 대한 사용자 답변
    | 'user_reject_change'                                         // 사용자가 파일 변경 거부·되돌림 — 서버가 다음 턴에 모델에게 전한다
    | 'user_unreject_change'                                       // 되돌리기 취소 — 아직 전하지 않은 되돌림과 상쇄(v1.2.7~)
    | 'test_llm_connection'                                        // 설정 패널 연결 테스트 (서버 경유)
    | 'fetch_models'                                               // 모델 목록 조회 (서버 경유, 출처=LiteLLM)
    | 'sdk_transcript_ack'                                         // 세션 기록 조각 확인응답
    | 'sdk_transcript_restore_begin' | 'sdk_transcript_restore_chunk' | 'sdk_transcript_restore_end'  // 복원 업로드
    | 'sdk_transcript_restore_abort'                               // 복원 결과를 기다리다 포기
    | 'skills_sync'                                                // 내 스킬 전체 집합(서버가 광고할 때만)
    | 'user_steer'                                                 // 실행 중 추가 지시(서버가 session_init.config.steer를 광고할 때만)
    // Server → Client
    | 'tool_request' | 'status_update' | 'progress_update'
    | 'tool_cancel'                                                // 서버가 위임 왕복을 포기 → 실행 중단
    | 'tool_call_start'                                            // 도구 실행 시작(진행 표시)
    | 'tool_call_update' | 'agent_text' | 'agent_complete' | 'agent_activity' | 'finding_added'
    | 'config_push' | 'session_init' | 'error'
    | 'phase_enter' | 'phase_exit'                                 // phase 전환 명시
    | 'modified_file_diff'                                         // 즉시 발송 unified diff
    | 'approval_request'                                           // Plan Mode 승인 요청
    | 'approval_resolved'                                          // 승인 게이트 해소 통지 (카드 닫기)
    | 'clarification_request'                                      // AskUser — 구현 중 사용자에게 질문
    | 'test_llm_connection_result'                                 // 설정 패널 연결 테스트 응답
    | 'fetch_models_result'                                        // 모델 목록 응답
    | 'fetch_vllm_models_result'                                   // 〃 (구 이름, 서버 호환용)
    | 'sdk_transcript_append' | 'sdk_transcript_commit'            // 세션 기록 복제(조각 · 턴 경계)
    | 'sdk_transcript_restore_result'                              // 복원 결과
    | 'skills_sync_result'                                         // 내 스킬 동기화 결과(합친 카탈로그 · 거부 사유)
    | 'steer_status'                                               // 추가 지시의 상태 전이(accepted · queued · started · completed · dropped · rejected)
    // 양방향
    | 'ping' | 'pong';

/**
 * 사용자 PC 셸에서 **실측된** 인터프리터 절대경로. 감지 못한 항목은 키 자체가 없다.
 *
 * ⚠ "있을 법한 것"을 채우지 말 것 — 이 필드의 존재 이유가 **서버·모델의 추측을 없애는 것**이다.
 *   비어 있으면 `null`을 보내고, 서버는 아무 안내도 덧붙이지 않는다.
 */
export interface InterpreterPaths {
    python3?: string;
    python?: string;
    node?: string;
}

/** 클라이언트 환경 메타데이터. 세션 시작 시 1회 + 재연결 시 재발송. */
export interface WorkspaceMetadata {
    workspace_label: string;
    client_os: 'windows' | 'linux' | 'macos';
    shell: 'bash' | 'git-bash' | 'wsl-bash' | 'powershell' | 'cmd';
    deepassist_md: string | null;
    test_runner_hint: string | null;
    interpreters: InterpreterPaths | null;
    protocol_version: number;
    /**
     * 설치된 확장 버전(`package.json`). 서버가 "누가 몇 버전으로 붙어 있나"를 로그로
     * 남기는 데 쓴다 — 구버전 확장은 이 필드가 없고, 서버는 그것도 정보로 취급한다.
     */
    client_version?: string;
    /** 세션 기록 동기화 지원(docs/design/client-owned-transcript.html §06). 사용자가 껐으면 없음. */
    transcript?: { sync: number };
}

export interface WSMessage {
    type: MessageType;
    payload: Record<string, any>;
}

/**
 * 서버가 **사번 없는 접속을 거절**할 때의 close 코드. **서버 `ws/handler.py`의
 * `IDENTITY_REQUIRED_CLOSE_CODE`와 한 세트**(`tests/test_identity_gate.py`가 대조).
 *
 * 이 코드로 닫히면 재연결을 예약하지 않는다 — 같은 헤더로 다시 붙어 봐야 같은 답이고, 서버
 * 로그만 도배한다. 거절 이유는 close 직전의 `error` 프레임(code=identity_required)이 채팅·
 * 토스트로 나른다. 다시 붙는 것은 사용자의 "재연결"(확장 업데이트·PC 확인 뒤)뿐이다.
 */
export const IDENTITY_REQUIRED_CLOSE_CODE = 4401;
/**
 * 다른 연결(다른 창·다른 PC, 같은 사번)이 이 대화를 복원하며 서버가 이 연결을 닫았다.
 * 서버 `deepassist/ws/registry.py`의 `EVICT_CLOSE_CODE`와 **한 세트**다.
 * 재연결은 평소처럼 하되 **그 대화를 다시 복원하지 않는다** — 두 창이 같은 대화를 번갈아 빼앗는
 * 순환을 막는다(세션 기록 설계 §06 · §18 L3). 같은 클라의 재접속에서는 퇴거되는 소켓이 이미 버린
 * 소켓이라 [R2] 가드가 이 코드를 무시한다 — 그것이 정상이다.
 */
export const EVICTED_CLOSE_CODE = 4409;

export interface WSRequest {
    type: MessageType;
    id: string;
    payload: Record<string, any>;
}

/** 연결 상태 정보 — UI가 진단 표시/액션 결정에 사용 */
export interface ConnectionInfo {
    connected: boolean;
    lastError: string;          // 마지막 연결 실패 사유 (사람-읽기 형태)
    reconnectAttempt: number;   // 이번 끊김 이후 **자동으로** 시도한 횟수 (성공·수동 재연결에서 0으로)
    maxAutoAttempts: number;    // 자동 재연결 상한 — 이만큼 연속 실패하면 멈춘다
    autoReconnectHalted: boolean; // 상한에 닿아 자동 재연결을 멈췄는지 (사용자의 "재연결"만 풀 수 있다)
    rejected: boolean;          // 서버가 접속을 거절했는지(close 4401 — 사번 없음). 자동 재연결하지 않는다
    evicted: boolean;           // 다른 연결이 이 대화를 이어받아 서버가 닫았는지(close 4409). 다음 접속까지만 참
    hasEverConnected: boolean;  // 세션 중 한 번이라도 성공한 적 있는지 (첫 실패 안내용)
}

type MessageHandler = (msg: WSMessage) => void | Promise<void>;

/**
 * API Key 동기 조회 seam — 구현체는 util/credential-store.ts의 CredentialStore.
 * 키는 **프로바이더별**로 나뉘어 있다(ADR-0005) — 인자를 없애면 남의 프로바이더 키가 실린다.
 */
export interface CredentialReader {
    get(provider: string): string;
    /** 프로바이더별 저장 키 전체(사본). 문서 RAG용 키 선택(`ragApiKey`)에 쓴다. */
    all(): Record<string, string>;
}

/**
 * 문서 RAG(임베딩·리랭커)에 쓸 키 — **현재 프로바이더와 무관하게** 사용자가 패널에 저장해 둔 키.
 *
 * 임베딩이 부르는 곳은 LLM 벤더가 아니라 사내 게이트웨이이고, 그 게이트웨이는 사용자가 패널에 넣은
 * 키(사용자별 발급 키)만 받는다(서버 ADR-0016). vLLM처럼 키 입력란이 없는 프로바이더를 골라도 다른
 * 프로바이더 칸에 저장해 둔 키는 그대로 유효하므로, 현재 프로바이더 키 → 없으면 저장된 키 중 하나
 * (프로바이더 id 정렬순 첫 비어 있지 않은 값)를 `provider_config.rag_api_key`로 따로 싣는다.
 * ⚠ `api_key`에 섞지 않는다 — 그 칸은 LLM 실행·연결 테스트가 프로바이더 엔드포인트로 보내는 값이라
 *   vLLM에 OpenAI 키가 실려 나간다(ADR-0002·0005). 이 필드는 서버가 rag에만 넘긴다.
 */
export function ragApiKey(credentials: CredentialReader | null, provider: string): string {
    if (!credentials) return '';
    const own = provider ? credentials.get(provider) : '';
    if (own) return own;
    const saved = credentials.all();
    for (const id of Object.keys(saved).sort()) {
        if (saved[id]) return saved[id];
    }
    return '';
}

export class WSClient {
    private ws: WebSocket | null = null;
    private url: string;
    private token: string;
    private handlers: Map<string, MessageHandler[]> = new Map();
    private reconnectAttempts = 0;
    /**
     * 자동 재연결 상한. 이만큼 **연속** 실패하면 멈추고 사용자의 "재연결"을 기다린다.
     *
     * ⚠ 예전엔 10회 백오프 뒤 **60초 간격 무한 폴링**이었다. 서버가 오래 죽어 있거나 주소가
     *   틀린 클라가 영원히 두드려, 서버 로그에 같은 접속 줄이 도배됐다(2026-09-28). 자리를
     *   비운 사이의 자동 복구보다 "서버를 두드리지 않는 것"을 택했다 — 다시 붙는 것은
     *   사용자가 채팅의 연결 상태를 클릭하거나 알림의 "재연결" 버튼을 눌러 결정한다.
     */
    private readonly maxAutoAttempts = 3;
    private autoReconnectHalted = false;
    private rejected = false;
    private evicted = false;
    private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    private pingTimer: ReturnType<typeof setInterval> | null = null;
    // ⚠ **송신 주기와 판정 주기를 같은 값으로 묶지 말 것.** 예전엔 30초 타이머 하나가 ping
    //   송신과 half-open 판정을 겸했는데, 판정식(65초)을 30초 tick에서만 검사하므로 실제
    //   감지는 tick 30/60/90 중 **90초**에 일어났다("최대 65초"는 코드를 잘못 읽은 것).
    //   tick을 잘게 쪼개 감지 지연을 판정식에 맞춘다.
    private readonly pingIntervalMs = 15000;      // 앱 레벨 ping 송신 주기
    private readonly livenessTickMs = 5000;       // 생존 판정 검사 주기
    private readonly deadAfterMs = 45000;         // 이 시간 동안 아무 수신이 없으면 죽은 연결
    private lastPongAt = 0;                  // [R4] 마지막 pong 수신 시각 — half-open 감지용
    private lastPingSentAt = 0;              // 마지막 ping 송신 시각(송신 주기 판정용)
    /**
     * 앱 ping마다 번호를 붙이고 **그 ping을 보낸 시점에 열려 있던 턴**(`turnProbe`)을 기록해 둔다. 서버의 pong은 번호를 돌려주고
     * `turn_running`(서버에 실행 중인 턴이 있는가)을 싣는다 — 같은 WS에서 `user_message`가 ping보다 먼저 처리되므로, 그 턴을
     * 연 뒤에 보낸 ping의 `turn_running=false`는 **그 턴에 대한 서버의 답**이다(서버 `pong_payload`). 판정은 컨트롤러가 한다 —
     * 여기서는 짝짓기만 한다. 구 서버는 `turn_running`을 싣지 않으므로 "모름"으로 둔다.
     */
    private pingSeq = 0;
    private pingTurns: Map<number, number> = new Map();
    private turnProbe: (() => number | null) | null = null;
    private turnStateListener: ((state: { turn: number; running: boolean }) => void) | null = null;
    /**
     * 전송하지 못한 `tool_result` 대기열.
     *
     * ⚠ 예전엔 미연결/half-open 상태의 `send()`가 메시지를 **조용히 버렸다.** 도구는 사용자
     *   PC에서 정상 완료했는데 서버는 영원히 받지 못하고, 도구 카드는 서버의 `tool_call_update`
     *   로만 완료 표시되므로 스피너가 끝없이 돌았다(2026-08-27). 재연결 후 다시 보내면 서버가
     *   `absorb_late_result`로 부수효과(파일 수정)만이라도 흡수한다.
     * ⚠ **턴을 되살리지는 못한다** — 서버는 끊길 때 실행 태스크를 취소하므로 재연결은 새 세션이다.
     *   이건 유실 은폐가 아니라 완화이고, 근본 해결은 "끊김을 견디는 턴 재개" 설계다(미구현).
     */
    private unsentToolResults: { at: number; message: WSMessage }[] = [];
    private readonly maxUnsent = 20;              // 무한 증식 방지
    private readonly unsentTtlMs = 120000;        // 이보다 오래된 결과는 보내도 의미가 없다
    private connectPromise: Promise<void> | null = null;  // [R3] 진행 중인 connect 시도(중복 방지)
    private connected = false;
    private lastError = '';
    private hasEverConnected = false;
    private _onConnectionChange: ((info: ConnectionInfo) => void) | null = null;
    // API Key는 settings.json이 아니라 OS 키체인에 있다(CredentialStore). sendPrompt가
    // 동기 경로라 동기 get()만 쓴다 — 값은 activate에서 미리 로드해 캐시돼 있다.
    private credentials: CredentialReader | null = null;
    // 설정 실효값의 단일 출처. 설정 패널(`settings-view.ts`)과 **같은 인스턴스**를 공유해야
    // 저장한 값과 조회하는 값이 갈리지 않는다.
    private settings: EffectiveSettings;
    /** 출력 채널 로그 seam — 유실/재전송처럼 **사용자가 알아야 하는** 사건만 남긴다. */
    private logger: { log(message: string): void } | null = null;
    /**
     * 접속 사용자 신원 — **업그레이드 요청 헤더**로 실어 보낸다(`util/identity.ts`).
     *
     * ⚠ `workspace_metadata`가 아니라 헤더인 이유: 서버가 `connection open` **직후에** 로그를
     *   찍어야 하는데, 메타는 셸 감지·인터프리터 실측을 기다려 1~2초 뒤에 도착한다.
     * ⚠ 값이 늦게 채워지면 다음 접속부터 실린다 — 소켓 헤더는 열 때 한 번 정해진다.
     */
    private identityHeaders: Record<string, string> = {};
    /**
     * `dispose()` 뒤인가 — 끝낸 대화 탭의 연결이다(multi-session-tabs.html §05). 그 뒤의 `connect()`·`manualReconnect()`는
     * 소켓을 만들지 않는다. `disconnect()`만으로는 자동 재연결 정지 안내의 "재연결" 버튼이 끝낸 세션의 소켓을 되살렸다.
     */
    private disposed = false;
    /**
     * 자동 재연결이 상한에 닿아 멈췄을 때 부른다. 있으면 클라가 직접 안내를 띄우지 않는다 — 탭이 여럿이면 서버 하나가
     * 내려가도 탭 수만큼 뜨므로 관리자가 한 번만 띄운다(§08 · §10 #31). 없으면 종전대로 이 클라가 띄운다.
     */
    private haltedListener: (() => void) | null = null;

    constructor(url: string, token: string = '', credentials?: CredentialReader,
                settings?: EffectiveSettings) {
        this.url = url;
        this.token = token;
        this.credentials = credentials ?? null;
        this.settings = settings ?? new EffectiveSettings('gtas');
    }

    private getInfo(): ConnectionInfo {
        return {
            connected: this.connected,
            lastError: this.lastError,
            reconnectAttempt: this.reconnectAttempts,
            maxAutoAttempts: this.maxAutoAttempts,
            autoReconnectHalted: this.autoReconnectHalted,
            rejected: this.rejected,
            evicted: this.evicted,
            hasEverConnected: this.hasEverConnected,
        };
    }

    private notifyState(): void {
        try { this._onConnectionChange?.(this.getInfo()); }
        catch (_) { }
    }

    private formatError(err: any): string {
        if (!err) return '알 수 없는 오류';
        if (typeof err === 'string') return err;
        const code = err.code || err.errno;
        const msg = err.message || String(err);
        return code ? `${code}: ${msg}` : msg;
    }

    /**
     * 현재 소켓을 확실히 떼어내고 파기한다.
     *
     * [R3] 새 소켓을 만들기 전/끊을 때 **반드시** 거쳐야 하는 경로. 예전엔 `this.ws`를 그냥
     * 덮어써서 이전 소켓이 살아남았고, 서버에는 같은 클라의 세션이 2~3개씩 동시에 남았다.
     * `this.ws`를 먼저 null로 떼기 때문에, 이후 이 소켓이 뒤늦게 뱉는 콜백은 전부
     * [R2] 정체성 가드에 걸려 무시된다.
     */
    private closeSocket(): void {
        const sock: any = this.ws;
        this.ws = null;
        if (!sock) return;
        try { sock.close(); } catch (_) { }
        try { sock.terminate?.(); } catch (_) { }
    }

    /**
     * 서버에 WebSocket 연결.
     *
     * [R3] 동시 호출을 막는다 — 재연결 타이머와 사용자의 "재연결" 클릭이 겹치면 예전엔
     * connect()가 중첩 실행되어 소켓이 여러 개 생겼다. 진행 중인 시도가 있으면 그 프라미스를 공유한다.
     */
    async connect(): Promise<void> {
        if (this.disposed) return;
        if (this.connectPromise) return this.connectPromise;
        let p: Promise<void>;
        p = this._connect().finally(() => {
            if (this.connectPromise === p) this.connectPromise = null;
        });
        this.connectPromise = p;
        return p;
    }

    private _connect(): Promise<void> {
        return new Promise((resolve, reject) => {
            try {
                const wsUrl = this.token
                    ? `${this.url}?token=${this.token}`
                    : this.url;

                const WebSocketImpl = require('ws') as any;
                this.closeSocket();
                const sock = new WebSocketImpl(wsUrl, {
                    handshakeTimeout: 15000,
                    perMessageDeflate: this.settings.get<boolean>('ws.perMessageDeflate', true),
                    headers: { ...this.identityHeaders },
                }) as any;
                this.ws = sock;

                const isCurrent = () => this.ws === sock;

                sock.onopen = () => {
                    if (!isCurrent()) {
                        try { sock.close(); } catch (_) { }
                        reject(new Error('연결 시도가 대체됨'));
                        return;
                    }
                    this.connected = true;
                    this.hasEverConnected = true;
                    this.reconnectAttempts = 0;
                    this.autoReconnectHalted = false;
                    this.rejected = false;
                    this.evicted = false;
                    this.lastError = '';
                    this.notifyState();
                    this.startPingPong();
                    this.flushUnsent();
                    resolve();
                };

                sock.onmessage = (event: MessageEvent) => {
                    if (!isCurrent()) return;
                    try {
                        const data: WSMessage = JSON.parse(
                            typeof event.data === 'string' ? event.data : event.data.toString()
                        );
                        this.handleMessage(data);
                    } catch (e) {
                        console.error('메시지 파싱 오류:', e);
                    }
                };

                sock.onclose = (ev: any) => {
                    if (!isCurrent()) {
                        reject(new Error('연결 시도가 대체됨'));
                        return;
                    }
                    this.connected = false;
                    this.stopPingPong();
                    if (ev?.code === IDENTITY_REQUIRED_CLOSE_CODE) {
                        this.rejected = true;
                        this.lastError = '서버가 접속을 거절함 — 사번을 확인할 수 없음';
                        this.logger?.log(`⛔ ${this.lastError} (close ${ev.code}${ev.reason ? ` ${ev.reason}` : ''})`);
                        this.notifyState();
                        return;
                    }
                    if (ev?.code === EVICTED_CLOSE_CODE) {
                        this.evicted = true;
                        this.logger?.log('↪ 다른 연결이 이 대화를 이어받아 서버가 연결을 닫음(close 4409) — 다시 접속한다');
                    }
                    this.notifyState();
                    this.scheduleReconnect();
                };

                sock.onerror = (err: any) => {
                    if (!isCurrent()) return;
                    this.lastError = this.formatError(err?.error || err?.message || err);
                    if (!this.connected) {
                        reject(new Error(this.lastError || 'WebSocket 연결 실패'));
                    }
                };
            } catch (e) {
                reject(e);
            }
        });
    }

    /**
     * 메시지 타입별 핸들러 등록
     */
    on(type: MessageType, handler: MessageHandler): void {
        const existing = this.handlers.get(type) || [];
        existing.push(handler);
        this.handlers.set(type, existing);
    }

    /**
     * 서버에 메시지 전송.
     *
     * @returns 실제 송신 성공 여부. 미연결·직렬화/전송 실패 시 false — 호출자가
     *   사용자에게 가시 피드백을 줄 수 있도록 (예: approval_response의 ack 회신).
     *   기존 호출 사이트는 반환값 무시해도 호환.
     */
    send(type: MessageType, id: string, payload: Record<string, any>): boolean {
        const message: WSMessage = {
            type,
            payload: { ...payload, id },
        };
        if (!this.ws || !this.connected) {
            console.warn('WebSocket 미연결 상태에서 전송 시도');
            this.holdIfCritical(type, message);
            return false;
        }
        try {
            this.ws.send(JSON.stringify(message));
            return true;
        } catch (e) {
            console.error('WebSocket 전송 실패:', e);
            this.holdIfCritical(type, message);
            return false;
        }
    }

    /**
     * 보내지 못한 메시지 중 **유실되면 안 되는 것만** 보관한다.
     *
     * 지금은 `tool_result` 하나다. 이건 사용자 PC에서 이미 일어난 일(파일 수정·명령 실행)의
     * 보고서라, 버리면 서버는 그 부수효과를 영영 모른다. `ping`·`tool_progress` 같은 것은
     * 다음 주기에 다시 나가므로 보관하지 않는다 — 큐에 넣으면 재연결 순간 낡은 하트비트가
     * 쏟아진다.
     */
    private holdIfCritical(type: MessageType, message: WSMessage): void {
        if (type !== 'tool_result') return;
        const now = Date.now();
        this.unsentToolResults = this.unsentToolResults
            .filter((e) => now - e.at < this.unsentTtlMs);
        if (this.unsentToolResults.length >= this.maxUnsent) {
            const dropped = this.unsentToolResults.shift();
            this.log(`⚠️ 미전송 tool_result 상한 초과 — 가장 오래된 1건 폐기 `
                + `(id=${(dropped?.message.payload as any)?.id ?? '-'})`);
        }
        this.unsentToolResults.push({ at: now, message });
        this.log(`⚠️ tool_result 전송 실패 — 재연결 후 재전송 대기 `
            + `(id=${(message.payload as any)?.id ?? '-'}, 대기 ${this.unsentToolResults.length}건)`);
    }

    /**
     * 재연결 직후 보관분을 다시 보낸다.
     *
     * ⚠ 서버는 끊길 때 실행 태스크를 취소하므로 이 결과가 **턴을 되살리지는 못한다.**
     *   서버는 주인 없는 결과로 받아 부수효과만 흡수한다(`session.absorb_late_result`).
     *   여기서 조용히 성공한 척하지 않도록, 보낸 사실을 반드시 로그로 남긴다.
     */
    private flushUnsent(): void {
        if (this.unsentToolResults.length === 0) return;
        const now = Date.now();
        const pending = this.unsentToolResults;
        this.unsentToolResults = [];
        let sent = 0, expired = 0;
        for (const entry of pending) {
            if (now - entry.at >= this.unsentTtlMs) { expired++; continue; }
            try {
                this.ws?.send(JSON.stringify(entry.message));
                sent++;
            } catch (_e) {
                this.unsentToolResults.push(entry);
            }
        }
        this.log(`재연결 — 보관하던 tool_result ${sent}건 재전송`
            + `${expired ? `, ${expired}건은 유효기간 초과로 폐기` : ''}`
            + `${this.unsentToolResults.length ? `, ${this.unsentToolResults.length}건 재실패` : ''}`
            + ' (서버는 새 세션이라 부수효과 흡수용이다 — 중단된 턴은 되살아나지 않는다)');
    }

    /** 진단 로그 seam. 미설정이면 console로만 남는다. */
    private log(line: string): void {
        if (this.logger) this.logger.log(line);
        else console.warn(line);
    }

    setLogger(logger: { log(message: string): void } | null): void {
        this.logger = logger;
    }

    /**
     * 접속 사용자 신원을 업그레이드 헤더로 등록한다. 다음 `connect()`부터 실린다.
     *
     * ⚠ **`encodeURIComponent`가 필수다.** 이름·부서는 한글이고, HTTP 헤더 값은 latin-1
     *   범위여야 한다(서버 Starlette도 latin-1로 디코드한다) — 그냥 넣으면 `ws`가 던지거나
     *   서버에서 깨진다. 서버 `ws/handler.py`가 `unquote`로 되돌린다.
     * ⚠ 빈 값은 헤더 자체를 만들지 않는다 — 서버는 "헤더 없음"을 **미보고**로 읽는다.
     */
    setIdentity(identity: {
        employeeNo: string; userName: string; department: string; status: string;
        detail?: string; localIp?: string;
    }): void {
        const h: Record<string, string> = {};
        const put = (key: string, value: string) => {
            const v = (value || '').trim();
            if (v) h[key] = encodeURIComponent(v);
        };
        put('x-gtas-employee-no', identity.employeeNo);
        put('x-gtas-user-name', identity.userName);
        put('x-gtas-department', identity.department);
        put('x-gtas-identity-status', identity.status);
        put('x-gtas-identity-detail', identity.detail || '');
        put('x-gtas-client-ip', identity.localIp || '');
        this.identityHeaders = h;
    }

    /**
     * 사용자 프롬프트 전송.
     *
     * @param attachedPaths    사용자가 명시 첨부한 파일/폴더 절대 경로
     * @param activeFile       (폐지됨) 활성 파일 자동 첨부 제거 — 항상 null. 와이어 계약(active_file) 유지용 잔여 파라미터
     * @param attachedSnippets editor에서 선택한 코드 영역 본문 — 서버가 prompt에 직접 임베드
     * @param clientTurn       대화 안의 턴 번호(세션 기록 동기화). 없으면 필드를 싣지 않는다.
     * @param auto             복원 직후 자동 이어가기 메시지인가(서버는 로그에만 쓴다).
     * @returns 실제로 소켓에 썼는가. 거짓이면 서버는 이 메시지를 모른다 — 턴 번호를 쓰지 말 것.
     */
    sendPrompt(
        prompt: string,
        app: string,
        workspace: string,
        os: string = 'macos',
        mode: string = 'agent',
        attachedPaths: string[] = [],
        activeFile: string | null = null,
        attachedSnippets: { file: string; start_line: number; end_line: number; text: string }[] = [],
        clientTurn?: number,
        auto: boolean = false,
        skill?: string,
    ): boolean {
        if (!this.ws || !this.connected) {
            if (!auto) vscode.window.showErrorMessage('DeepAssist 서버에 연결되어 있지 않습니다.');
            return false;
        }

        const cfg = this.settings;
        const provider = cfg.get<string>('llmProvider', '') || '';
        const perProvider = cfg.get<Record<string, { model?: string }>>('providerConfigs', {}) || {};
        const providerConfig = {
            provider,
            model: (perProvider[provider] || {}).model || '',
            api_key: this.credentials?.get(provider) || '',
            rag_api_key: ragApiKey(this.credentials, provider),
        };

        const message: WSMessage = {
            type: 'user_message',
            payload: {
                prompt,
                app,
                workspace,
                os,
                mode,
                provider_config: providerConfig,
                conversation_history: [],
                attached_paths: attachedPaths,
                active_file: activeFile,
                attached_snippets: attachedSnippets,
                ...(typeof clientTurn === 'number' ? { client_turn: clientTurn } : {}),
                ...(auto ? { auto: true } : {}),
                ...(skill ? { skill } : {}),
            },
        };

        try {
            this.ws.send(JSON.stringify(message));
            return true;
        } catch (e) {
            console.error('user_message 전송 실패:', e);
            return false;
        }
    }

    /**
     * 클라이언트 환경 메타데이터 전송.
     * 세션 시작 직후 + WS 재연결 직후 호출. 서버는 Session.workspace_meta에 캐싱.
     */
    sendWorkspaceMetadata(meta: WorkspaceMetadata): void {
        if (!this.ws || !this.connected) return;
        const message: WSMessage = { type: 'workspace_metadata', payload: { ...meta } };
        this.ws.send(JSON.stringify(message));
    }

    /**
     * 내 스킬 동기화(skills-ui.html §08) — PC 폴더의 SKILL.md **전체 집합**. 전용 송신이다: 범용 `send()`는 payload에
     * id를 끼우고 끊긴 동안 보류 큐에 넣을 수 있는데, 동기화는 다음 session_init이 어차피 새로 보낸다.
     * @returns 보냈으면 true. 미연결이면 false(보류하지 않는다).
     */
    sendSkillsSync(seq: number, skills: { name: string; content: string }[]): boolean {
        if (!this.ws || !this.connected) return false;
        try {
            this.ws.send(JSON.stringify({ type: 'skills_sync', payload: { seq, skills } } as WSMessage));
            return true;
        } catch (e) {
            console.error('내 스킬 동기화 전송 실패:', e);
            return false;
        }    }

    /**
     * 새 대화 시작. 서버 세션의 대화 히스토리·review 누적 상태 비움.
     * workspace_meta·client_os 같은 환경 정보는 보존(재push 불필요).
     */
    sendSessionReset(): void {
        if (!this.ws || !this.connected) return;
        const message: WSMessage = { type: 'session_reset', payload: {} };
        this.ws.send(JSON.stringify(message));
    }

    /**
     * 장시간 도구 실행 중 heartbeat. 서버 bridge가 받으면 해당
     * request_id의 timeout deadline을 (now + initial_timeout)으로 갱신하여
     * 빌드/대용량 처리가 도구별 고정 timeout을 초과해도 timeout 폴백 회피.
     *
     * 클라이언트 tool-executor가 장시간 작업(Bash, RunInTerminal 등) 진행 중
     * 25초 간격으로 호출. id는 서버가 발송한 tool_request의 id.
     */
    sendToolProgress(id: string, elapsedSeconds: number, message: string = ''): void {
        if (!this.ws || !this.connected) return;
        const msg: WSMessage = {
            type: 'tool_progress',
            payload: { id, elapsed_seconds: elapsedSeconds, message },
        };
        try {
            this.ws.send(JSON.stringify(msg));
        } catch (_e) {
        }
    }

    /**
     * 연결 상태 변경 콜백 등록. 콜백은 ConnectionInfo를 받음.
     */
    onConnectionChange(callback: (info: ConnectionInfo) => void): void {
        this._onConnectionChange = callback;
        this.notifyState();
    }

    /**
     * 사용자가 명시적으로 재연결 요청.
     * 자동 시도 카운터를 리셋하고 즉시 시도 — 자동 재연결이 멈춘 상태를 푸는 **유일한** 경로다.
     */
    async manualReconnect(): Promise<void> {
        if (this.disposed) return;
        this.clearReconnectTimer();
        this.reconnectAttempts = 0;
        this.autoReconnectHalted = false;
        this.rejected = false;
        this.stopPingPong();
        this.closeSocket();
        this.connectPromise = null;
        this.connected = false;
        this.notifyState();
        try {
            await this.connect();
        } catch (_) {
        }
    }

    /**
     * 연결 종료
     */
    disconnect(): void {
        this.stopPingPong();
        this.clearReconnectTimer();
        this.closeSocket();
        this.connectPromise = null;
        this.connected = false;
    }

    /**
     * 연결을 끝낸다 — `disconnect()`에 더해 그 뒤의 연결 시도를 모두 무시한다. 연결 통지는 내지 않는다(소켓을 먼저 비워
     * `onclose`가 정체성 가드에 걸린다) — 끝낸 대화의 버퍼·meta에 "끊김"이 남지 않는다.
     */
    dispose(): void {
        this.disposed = true;
        this.disconnect();
        this.unsentToolResults = [];
        this.haltedListener = null;
    }

    get isDisposed(): boolean {
        return this.disposed;
    }

    /** 자동 재연결 정지 안내를 대신 띄울 쪽(관리자). 등록하면 이 클라는 토스트를 띄우지 않는다. */
    onReconnectHalted(fn: (() => void) | null): void {
        this.haltedListener = fn;
    }

    get isConnected(): boolean {
        return this.connected;
    }

    /** 지금 열려 있는 턴의 번호(없으면 null)를 돌려주는 함수 — 확장이 `ChatController.openTurnId`를 넣는다. */
    setTurnProbe(fn: (() => number | null) | null): void {
        this.turnProbe = fn;
    }

    /** 서버가 pong으로 "그 턴이 실행 중인가"를 알려 올 때마다 부른다(`turn`은 그 ping을 보낼 때 열려 있던 턴). */
    onServerTurnState(fn: ((state: { turn: number; running: boolean }) => void) | null): void {
        this.turnStateListener = fn;
    }

    // ── 내부 메서드 ──

    private handleMessage(msg: WSMessage): void {
        if (msg.type === 'ping') {
            this.send('pong', '', {});
            return;
        }
        this.lastPongAt = Date.now();
        if (msg.type === 'pong') {
            this.noteServerTurnState(msg.payload);
            return;
        }

        const handlers = this.handlers.get(msg.type) || [];
        for (const handler of handlers) {
            try {
                handler(msg);
            } catch (e) {
                console.error(`핸들러 오류 (${msg.type}):`, e);
            }
        }
    }

    private clearReconnectTimer(): void {
        if (this.reconnectTimer) {
            clearTimeout(this.reconnectTimer);
            this.reconnectTimer = null;
        }
    }

    private scheduleReconnect(): void {
        this.clearReconnectTimer();
        if (this.disposed) return;
        if (this.reconnectAttempts >= this.maxAutoAttempts) {
            this.autoReconnectHalted = true;
            this.logger?.log(`⚠️ 자동 재연결 ${this.maxAutoAttempts}회 연속 실패 — 중단. `
                + `다시 붙으려면 "재연결"을 누르세요. 마지막 오류: ${this.lastError || '알 수 없음'}`);
            this.notifyState();
            if (this.haltedListener) {
                try { this.haltedListener(); } catch (_) { }
                return;
            }
            void vscode.window.showWarningMessage(
                `DeepAssist 서버에 ${this.maxAutoAttempts}회 연속 연결하지 못해 자동 재연결을 멈췄습니다. `
                + '서버 주소를 확인한 뒤 재연결하세요.',
                '재연결',
            ).then((choice) => {
                if (choice === '재연결') void this.manualReconnect();
            });
            return;
        }
        const delay = 1000 * Math.pow(2, this.reconnectAttempts);
        this.reconnectAttempts++;
        this.autoReconnectHalted = false;
        console.log(`재연결 시도 ${this.reconnectAttempts}/${this.maxAutoAttempts} (${delay}ms 후)`);

        this.notifyState();

        this.reconnectTimer = setTimeout(async () => {
            this.reconnectTimer = null;
            try {
                await this.connect();
            } catch (e: any) {
                this.lastError = this.formatError(e);
            }
        }, delay);
    }

    /**
     * heartbeat 시작.
     *
     * [R4] ping을 보내는 것만으로는 부족하다 — 서버가 죽거나 경로가 끊겨도 소켓이 OPEN으로
     * 남는 half-open 상태에서는 `send()`가 조용히 성공하고 UI는 계속 "연결됨"을 표시한다.
     * (서버는 `handler.py`에서 PING에 PONG으로 답한다.) 응답이 2주기 넘게 없으면
     * 죽은 연결로 판정하고 직접 끊어 재연결 사이클에 태운다.
     */
    private startPingPong(): void {
        this.stopPingPong();
        const now = Date.now();
        this.lastPongAt = now;
        this.lastPingSentAt = now;
        this.pingTimer = setInterval(() => {
            if (!this.connected) return;
            const t = Date.now();
            if (t - this.lastPongAt > this.deadAfterMs) {
                console.warn('pong 무응답 — half-open 연결로 판정, 강제 재연결');
                this.lastError = '서버 응답 없음 (heartbeat 시간 초과)';
                this.stopPingPong();
                this.closeSocket();
                this.connected = false;
                this.notifyState();
                this.scheduleReconnect();
                return;
            }
            if (t - this.lastPingSentAt >= this.pingIntervalMs) {
                this.lastPingSentAt = t;
                const seq = ++this.pingSeq;
                const turn = this.probeOpenTurn();
                if (turn !== null) this.pingTurns.set(seq, turn);
                while (this.pingTurns.size > 8) this.pingTurns.delete(this.pingTurns.keys().next().value as number);
                this.send('ping', '', { seq });
            }
        }, this.livenessTickMs);
    }

    private stopPingPong(): void {
        if (this.pingTimer) {
            clearInterval(this.pingTimer);
            this.pingTimer = null;
        }
        this.pingTurns.clear();
    }

    private probeOpenTurn(): number | null {
        try {
            const turn = this.turnProbe ? this.turnProbe() : null;
            return typeof turn === 'number' ? turn : null;
        } catch (e) {
            console.error('열린 턴 조회 실패:', e);
            return null;
        }
    }

    private noteServerTurnState(payload: Record<string, any> | undefined): void {
        const seq = payload && payload.seq;
        const running = payload && payload.turn_running;
        if (typeof seq !== 'number' || typeof running !== 'boolean') return;
        const turn = this.pingTurns.get(seq);
        this.pingTurns.delete(seq);
        if (turn === undefined || !this.turnStateListener) return;
        try {
            this.turnStateListener({ turn, running });
        } catch (e) {
            console.error('서버 턴 상태 처리 실패:', e);
        }
    }
}
