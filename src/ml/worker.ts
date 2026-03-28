/**
 * ML Classifier Worker
 *
 * Runs either as a Node.js worker thread OR as a child process (when hosted by Bun,
 * which crashes on native ONNX addons inside worker_threads).
 *
 * Auto-detects mode: if parentPort is available → worker_threads; otherwise → child process IPC.
 *
 * Message protocol (identical in both modes):
 *   IN:  { type: 'classify', id: string, text: string }
 *   IN:  { type: 'ping' }
 *   OUT: { type: 'ready' }
 *   OUT: { type: 'result', id: string, label: string, score: number, latency: number }
 *   OUT: { type: 'error', id: string, error: string }
 *   OUT: { type: 'pong' }
 */

import { parentPort } from 'node:worker_threads';
import { ROUTING_LABELS, ML_MODEL_ID } from './labels.js';

// Unified send/receive — same code works in both worker_thread and child_process IPC modes
const send = (msg: unknown) => {
  if (parentPort) {
    parentPort.postMessage(msg);
  } else if (process.send) {
    process.send(msg);
  }
};

const onMessage = (handler: (msg: { type: string; id?: string; text?: string }) => void) => {
  if (parentPort) {
    parentPort.on('message', handler);
  } else {
    process.on('message', handler as any);
  }
};

let classify: ((text: string, labels: string[]) => Promise<{ labels: string[]; scores: number[] }>) | null = null;
let ready = false;

async function init() {
  try {
    const { pipeline, env } = await import('@huggingface/transformers' as any);

    env.allowLocalModels = false;

    const pipe = await pipeline('zero-shot-classification', ML_MODEL_ID, {
      dtype: 'q8',
    });

    classify = async (text: string, labels: string[]) => {
      const result = await pipe(text, labels, { multi_label: false });
      return result as { labels: string[]; scores: number[] };
    };

    ready = true;
    send({ type: 'ready' });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    send({ type: 'init_error', error: msg });
  }
}

onMessage(async (msg) => {
  if (msg.type === 'ping') {
    send({ type: 'pong', ready });
    return;
  }

  if (msg.type === 'classify') {
    if (!ready || !classify) {
      send({ type: 'error', id: msg.id, error: 'model not ready' });
      return;
    }

    const start = Date.now();
    try {
      const result = await classify(msg.text!, Array.from(ROUTING_LABELS));
      send({
        type: 'result',
        id: msg.id,
        label: result.labels[0],
        score: result.scores[0],
        latency: Date.now() - start,
      });
    } catch (err) {
      send({
        type: 'error',
        id: msg.id,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
});

init();
