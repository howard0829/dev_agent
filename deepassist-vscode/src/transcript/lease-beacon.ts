/**
 * 창 간 잠금의 생존 표지(beacon) — 이 확장 호스트가 살아 있는 동안만 존재하는 로컬 IPC 엔드포인트.
 *
 * 왜: 잠금(`lease.json`)의 주인이 살아 있는지를 pid로만 보면, 비정상 종료 뒤 **그 pid를 다른 프로세스가 받으면**
 * 죽은 주인이 살아 있는 것으로 보인다. Linux는 `/proc`의 시작 표식(`proc_start`)이 가려 주지만 Windows · macOS에는 그것이 없어
 * 크래시 뒤 재실행에서 대화가 최대 10분 "다른 창에서 쓰는 중"으로 막혔다(2026-12-04, 실제 VSCode에서 재현).
 * 표지는 프로세스가 죽으면 OS가 함께 거둔다 — Windows named pipe는 마지막 핸들과 함께 사라지고(ENOENT),
 * Unix 소켓은 크래시로 파일이 남아도 듣는 쪽이 없다(ECONNREFUSED). pid 재사용과 무관하다.
 *
 * 판정(`probeBeacon`): 접속되면 `alive` · 주인이 죽었다는 확정 증거면 `dead` · 그 밖(권한 · 바쁨 · 시간 초과)은 `unknown`.
 * 확정 증거는 OS마다 다르다 — Windows는 pipe가 없음(ENOENT), Unix는 **파일은 있는데 듣는 쪽이 없음**(ECONNREFUSED)뿐이다.
 * Unix에서 파일이 없음(ENOENT)은 `unknown`이다: 크래시는 파일을 남기므로 ENOENT는 죽음이 아니라 "누가 지웠다"일 수 있고,
 * 그때 주인은 살아 있다(독립 리뷰, 2026-12-04 — 지운 뒤 `heal`까지 최대 30초 살아 있는 잠금을 빼앗을 수 있었다).
 * ⚠ `dead`만 판정에 쓴다 — `unknown`은 종전 판정(pid)으로 넘긴다. 남의 살아 있는 잠금을 빼앗는 쪽으로 틀리지 않게.
 * ⚠ 엔드포인트는 **듣기 시작한 뒤에만** 내준다(`endpoint()`). 듣기 전에 잠금에 적으면 그 사이 다른 창이 `dead`로 읽는다.
 * ⚠ Unix 소켓 파일이 지워지면(사용자 · 정리 도구) 그동안은 `unknown`(종전 pid 판정)이다 — 30초마다 파일을 보고 없으면 다시 연다(`heal`).
 * ⚠ **같은 표지의 확인은 `BeaconProber`로 묶는다**(진행 중인 확인 공유 · `alive`만 `ALIVE_REUSE_MS` 재사용). 멈춘 주인은 접속을 받지 못해
 *   대기열에 쌓이고, macOS는 대기열(somaxconn 128)이 차면 ECONNREFUSED를 낸다 — 판정마다 새로 접속하면 살아 있는 잠금이 `dead`가 된다.
 *   남은 한계: 주인이 약 10분 넘게 멈추면 같은 일이 난다.
 * ⚠ 크래시 · 종료 시간 초과로 남은 소켓 파일은 지우지 않는다(0바이트 · 이름이 무작위라 다시 쓰이지 않는다). 지우면 그 이름을 적은
 *   잠금의 판정이 ECONNREFUSED(죽음)에서 ENOENT(모름)로 바뀌어 이 사고가 되살아난다.
 *   위치는 `~/.deepassist/run`이다(`/tmp` · macOS `$TMPDIR` · `XDG_RUNTIME_DIR`는 정리 도구나 로그아웃이 지운다).
 * ⚠ 경로가 소켓 길이 상한을 넘거나 듣기에 실패하면 표지 없이 간다(`endpoint()`가 undefined → 잠금은 종전 형식).
 * ⚠ `vscode`를 import하지 않는다 — 확장 호스트 없이 테스트한다.
 */
import * as fs from 'fs';
import * as net from 'net';
import * as os from 'os';
import * as path from 'path';
import { randomBytes } from 'crypto';

export type BeaconVerdict = 'alive' | 'dead' | 'unknown';

const PIPE_PREFIX = '\\\\.\\pipe\\deepassist-lease-';
const PIPE_RE = /^\\\\\.\\pipe\\deepassist-lease-[0-9a-f]{16}$/;
const SOCK_RE = /^lease-[0-9a-f]{16}\.sock$/;
/** Unix 소켓 경로 상한(바이트) — macOS `sun_path`는 104, Linux는 108이다. 여유를 둔다. */
const SOCK_PATH_MAX = 100;
const HEAL_MS = 30_000;
export const PROBE_TIMEOUT_MS = 1500;
/** `alive` 판정을 다시 쓰는 기간 — 머리말 "`BeaconProber`". 크래시 직후 이 기간 동안은 살아 있다고 보지만 그쪽으로 틀리면 빼앗지 않을 뿐이다. */
export const ALIVE_REUSE_MS = 5000;

/** 이 플랫폼에서 표지 엔드포인트 이름. Unix에서 경로가 너무 길면 undefined(표지 없이 간다). */
export function beaconEndpoint(id: string, platform: NodeJS.Platform = process.platform, home: string = os.homedir()): string | undefined {
    if (platform === 'win32') return PIPE_PREFIX + id;
    if (!home || !path.isAbsolute(home)) return undefined;
    const p = path.join(home, '.deepassist', 'run', `lease-${id}.sock`);
    return Buffer.byteLength(p) <= SOCK_PATH_MAX ? p : undefined;
}

/** 잠금 파일에서 읽은 엔드포인트가 이 플랫폼의 표지 형식인가(디스크에서 온 값이다 — 아무 곳에나 접속하지 않는다). */
export function isBeaconEndpoint(v: unknown, platform: NodeJS.Platform = process.platform): v is string {
    if (typeof v !== 'string' || !v) return false;
    if (platform === 'win32') return PIPE_RE.test(v);
    return path.isAbsolute(v) && SOCK_RE.test(path.basename(v)) && path.basename(path.dirname(v)) === 'run';
}

/** 이 오류 코드가 "주인이 죽었다"의 확정 증거인가 — 머리말 "판정" 참고. */
export function isDeadCode(code: unknown, platform: NodeJS.Platform = process.platform): boolean {
    return platform === 'win32' ? code === 'ENOENT' : code === 'ECONNREFUSED';
}

/** 표지에 접속해 본다. 접속은 곧바로 닫는다. */
export function probeBeacon(endpoint: string, timeoutMs: number = PROBE_TIMEOUT_MS, platform: NodeJS.Platform = process.platform): Promise<BeaconVerdict> {
    return new Promise((resolve) => {
        let done = false;
        let sock: net.Socket | undefined;
        const finish = (v: BeaconVerdict) => {
            if (done) return;
            done = true;
            clearTimeout(timer);
            try { sock?.destroy(); } catch { }
            resolve(v);
        };
        const timer = setTimeout(() => finish('unknown'), timeoutMs);
        try {
            sock = net.createConnection(endpoint);
        } catch {
            finish('unknown');
            return;
        }
        sock.once('connect', () => finish('alive'));
        sock.once('error', (e: any) => finish(isDeadCode(e?.code, platform) ? 'dead' : 'unknown'));
    });
}

/** 같은 표지의 확인을 묶는다(창마다 하나). 기억은 재사용 기간 안의 `alive`와 진행 중인 확인뿐이다(쌓이지 않는다). */
export class BeaconProber {
    private readonly inflight = new Map<string, Promise<BeaconVerdict>>();
    private readonly aliveAt = new Map<string, number>();

    constructor(
        private readonly probeFn: (endpoint: string) => Promise<BeaconVerdict> = (e) => probeBeacon(e),
        private readonly now: () => number = Date.now,
    ) { }

    probe(endpoint: string): Promise<BeaconVerdict> {
        const t = this.now();
        for (const [k, at] of this.aliveAt) if (t - at >= ALIVE_REUSE_MS) this.aliveAt.delete(k);
        if (this.aliveAt.has(endpoint)) return Promise.resolve('alive');
        const cur = this.inflight.get(endpoint);
        if (cur) return cur;
        const p = this.probeFn(endpoint).then((v) => {
            if (v === 'alive') this.aliveAt.set(endpoint, this.now());
            return v;
        }).finally(() => { this.inflight.delete(endpoint); });
        this.inflight.set(endpoint, p);
        return p;
    }

    /** 기억하는 표지 수(테스트 · 진단). */
    size(): number {
        return this.aliveAt.size + this.inflight.size;
    }
}

/** 이 확장 호스트의 표지. 창(프로세스)마다 하나 — 저장소가 잠금에 그 이름을 적는다. */
export class LeaseBeacon {
    private server?: net.Server;
    private listening = false;
    private disposed = false;
    private healTimer?: ReturnType<typeof setInterval>;
    private healing?: Promise<void>;
    private readonly name?: string;
    private readonly platform: NodeJS.Platform;

    constructor(
        private readonly log: (m: string) => void = () => undefined,
        opts: { platform?: NodeJS.Platform; home?: string; id?: string } = {},
    ) {
        this.platform = opts.platform || process.platform;
        this.name = beaconEndpoint(opts.id || randomBytes(8).toString('hex'), this.platform, opts.home ?? os.homedir());
    }

    /** 듣기 시작한다. 실패해도 던지지 않는다(표지 없이 간다 — 잠금 판정은 종전대로). */
    async start(): Promise<void> {
        if (!this.name) {
            this.log('창 간 잠금 — 생존 표지를 만들 수 없다(경로가 길다) — pid 판정만 쓴다');
            return;
        }
        await this.listen();
        if (this.platform !== 'win32' && !this.disposed) {
            this.healTimer = setInterval(() => { void this.heal(); }, HEAL_MS);
            this.healTimer.unref?.();
        }
    }

    /** 잠금에 적을 이름 — 듣는 중일 때만. */
    endpoint(): string | undefined {
        return this.listening && !this.disposed ? this.name : undefined;
    }

    /**
     * Unix 소켓 파일이 사라졌으면 다시 연다(주기 타이머 · 테스트). 듣고 있던 표지만 되살린다 — 처음부터 열지 못했으면
     * 다시 시도하지 않는다(같은 실패를 30초마다 로그에 남기지 않게).
     */
    heal(): Promise<void> {
        if (this.disposed || !this.listening || !this.name || this.platform === 'win32') return Promise.resolve();
        if (this.healing) return this.healing;
        this.healing = (async () => {
            try {
                await fs.promises.stat(this.name!);
                return;
            } catch (e: any) {
                if (e?.code !== 'ENOENT') return;
            }
            this.log('창 간 잠금 — 생존 표지가 사라져 다시 연다');
            await this.closeServer();
            await this.listen();
        })().finally(() => { this.healing = undefined; });
        return this.healing;
    }

    /** 닫는다 — ⚠ 잠금을 모두 푼 **뒤에** 부른다(먼저 닫으면 다른 창이 살아 있는 잠금을 `dead`로 읽는다). */
    async dispose(): Promise<void> {
        this.disposed = true;
        if (this.healTimer) clearInterval(this.healTimer);
        this.healTimer = undefined;
        await this.closeServer();
    }

    private async listen(): Promise<void> {
        const name = this.name!;
        try {
            if (this.platform !== 'win32') await fs.promises.mkdir(path.dirname(name), { recursive: true, mode: 0o700 });
            const server = net.createServer((s) => {
                s.on('error', () => undefined);
                s.destroy();
            });
            server.on('error', (e: any) => {
                if (this.server === server && this.listening) this.log(`창 간 잠금 — 생존 표지 오류: ${e?.code || e?.message || e}`);
            });
            await new Promise<void>((resolve, reject) => {
                server.once('error', reject);
                server.listen(name, () => {
                    server.off('error', reject);
                    resolve();
                });
            });
            if (this.disposed) {
                await new Promise<void>((r) => server.close(() => r()));
                return;
            }
            this.server = server;
            this.listening = true;
        } catch (e: any) {
            this.listening = false;
            this.log(`창 간 잠금 — 생존 표지를 열지 못했다(${e?.code || e?.message || e}) — pid 판정만 쓴다`);
        }
    }

    private async closeServer(): Promise<void> {
        const s = this.server;
        this.server = undefined;
        this.listening = false;
        if (!s) return;
        await new Promise<void>((r) => {
            try { s.close(() => r()); } catch { r(); }
        });
    }
}
