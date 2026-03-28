/**
 * Worker Pool for ML Classification
 *
 * Manages a fixed pool of workers that each run the MobileBERT zero-shot NLI model.
 *
 * Runtime detection:
 *   - Node.js → worker_threads (native, zero-copy)
 *   - Bun     → Node.js child_process with IPC
 *               (ONNX native addons segfault inside Bun worker_threads)
 *
 * Flow:
 *   1. Spawn N workers on pool creation
 *   2. Workers load MobileBERT async (30–200s cold start, cached after first download)
 *   3. classify() queues requests until a ready worker is available
 *   4. Times out after timeoutMs and returns null → heuristic fallback
 */

import { Worker } from 'node:worker_threads';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { createHash } from 'node:crypto';
import type { RoutingLabel } from './labels.js';
import { LABEL_TIER_MAP } from './labels.js';
import type { RoutingTier } from '../types.js';

const isBun = typeof (globalThis as any).Bun !== 'undefined';

export interface MLResult {
  tier: RoutingTier;
  label: RoutingLabel;
  score: number;
  latency: number;
  fromCache: boolean;
}

interface PendingRequest {
  resolve: (result: MLResult | null) => void;
  timer: ReturnType<typeof setTimeout>;
  startTime: number;
}

/** Unified interface over Worker and ChildProcess — same message-passing API */
interface WorkerLike {
  on(event: 'message', handler: (msg: any) => void): this;
  on(event: 'error', handler: (err: Error) => void): this;
  postMessage(msg: any): void;
  terminate(): Promise<void>;
}

interface WorkerState {
  worker: WorkerLike;
  ready: boolean;
  busy: boolean;
}

// LRU cache: prompt hash → ML result (2000 entries max)
const CACHE_MAX = 2000;
const cache = new Map<string, MLResult>();

function cacheGet(key: string): MLResult | undefined {
  const val = cache.get(key);
  if (val) { cache.delete(key); cache.set(key, val); }
  return val;
}

function cacheSet(key: string, val: MLResult): void {
  if (cache.size >= CACHE_MAX) cache.delete(cache.keys().next().value!);
  cache.set(key, val);
}

function promptKey(text: string): string {
  return createHash('sha1').update(text.slice(0, 512)).digest('hex');
}

/** Wraps a ChildProcess to match the WorkerLike interface */
function wrapChildProcess(child: ReturnType<typeof spawn>): WorkerLike {
  return {
    on(event: string, handler: any) { child.on(event, handler); return this; },
    postMessage(msg: any) { child.send(msg); },
    async terminate() { child.kill('SIGTERM'); },
  };
}

/**
 * Spawn one ML worker.
 * Bun: Node.js child process with IPC stdio to avoid native addon crash.
 * Node.js: worker_threads (zero-copy, lower overhead).
 */
function spawnMLWorker(workerPath: string): WorkerLike | null {
  if (isBun) {
    try {
      const nodeBin = process.env.NODE ?? 'node';
      const child = spawn(nodeBin, [workerPath], {
        stdio: ['pipe', 'pipe', 'pipe', 'ipc'],
      });
      // Surface worker stderr so errors are visible in server logs
      child.stderr?.pipe(process.stderr);
      return wrapChildProcess(child);
    } catch {
      return null;
    }
  }

  // Node.js — worker_threads
  try {
    return new Worker(workerPath) as unknown as WorkerLike;
  } catch {
    return null;
  }
}

export interface PoolOptions {
  size?: number;
  timeoutMs?: number;
}

export class MLWorkerPool {
  private workers: WorkerState[] = [];
  private pending = new Map<string, PendingRequest>();
  private queue: Array<{ id: string; text: string }> = [];
  private reqCounter = 0;
  private readonly timeoutMs: number;
  private workerPath: string;
  private initialized = false;

  constructor(opts: PoolOptions = {}) {
    this.timeoutMs = opts.timeoutMs ?? 50;

    const __filename = fileURLToPath(import.meta.url);
    const __dir = dirname(__filename);
    const ext = __filename.endsWith('.cjs') || __filename.endsWith('.js') ? '.js' : '.mjs';
    this.workerPath = join(__dir, `worker${ext}`);

    const poolSize = Math.max(1, Math.min(opts.size ?? 2, 4));
    for (let i = 0; i < poolSize; i++) this._spawnWorker();
  }

  private _spawnWorker(): void {
    const worker = spawnMLWorker(this.workerPath);
    if (!worker) return;

    const state: WorkerState = { worker, ready: false, busy: false };
    this.workers.push(state);

    worker.on('message', (msg: any) => {
      if (msg.type === 'ready') {
        state.ready = true;
        this.initialized = true;
        this._drain();
        return;
      }
      if (msg.type === 'init_error') {
        state.ready = false;
        return;
      }
      if (msg.type === 'pong') return;

      if (msg.type === 'result' || msg.type === 'error') {
        state.busy = false;
        const pending = this.pending.get(msg.id);
        if (!pending) return;
        clearTimeout(pending.timer);
        this.pending.delete(msg.id);

        if (msg.type === 'result') {
          const tier = LABEL_TIER_MAP[msg.label as RoutingLabel] ?? 'balanced';
          const result: MLResult = { tier, label: msg.label, score: msg.score, latency: msg.latency, fromCache: false };
          pending.resolve(result);
        } else {
          pending.resolve(null);
        }
        this._drain();
      }
    });

    worker.on('error', () => {
      state.ready = false;
      state.busy = false;
    });
  }

  private _drain(): void {
    if (this.queue.length === 0) return;
    const free = this.workers.find(w => w.ready && !w.busy);
    if (!free) return;
    const job = this.queue.shift()!;
    free.busy = true;
    free.worker.postMessage({ type: 'classify', id: job.id, text: job.text });
  }

  async classify(text: string): Promise<MLResult | null> {
    const key = promptKey(text);
    const cached = cacheGet(key);
    if (cached) return { ...cached, fromCache: true };

    if (!this.workers.some(w => w.ready)) return null;

    const id = `r${++this.reqCounter}`;
    return new Promise<MLResult | null>((resolve) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        const qi = this.queue.findIndex(q => q.id === id);
        if (qi !== -1) this.queue.splice(qi, 1);
        resolve(null);
      }, this.timeoutMs);

      this.pending.set(id, {
        resolve: (r) => { if (r) cacheSet(key, r); resolve(r); },
        timer,
        startTime: Date.now(),
      });

      const free = this.workers.find(w => w.ready && !w.busy);
      if (free) {
        free.busy = true;
        free.worker.postMessage({ type: 'classify', id, text });
      } else {
        this.queue.push({ id, text });
      }
    });
  }

  get isReady(): boolean { return this.initialized; }
  get cacheSize(): number { return cache.size; }

  async shutdown(): Promise<void> {
    await Promise.all(this.workers.map(w => w.worker.terminate()));
    this.workers = [];
  }
}
