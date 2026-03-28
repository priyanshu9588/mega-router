import { extractSignals } from './signals.js';
import { decideCategory, categoryFromML, buildThresholds } from './classifier.js';
import { selectModel } from './selector.js';
import { LABEL_CATEGORY_MAP, LABEL_TIER_MAP } from './ml/labels.js';
import type {
  RouterConfig,
  RouterThresholds,
  RoutingDecision,
  RoutingSignals,
  RoutingTier,
  MLOptions,
  TaskCategory,
} from './types.js';

export type {
  RouterConfig,
  RouterThresholds,
  RoutingDecision,
  RoutingSignals,
  RoutingTier,
  MLOptions,
  TaskCategory,
};
export type { TaskType, Script } from './types.js';
export type { MLResult } from './ml/pool.js';

/**
 * MegaRouter — multi-factor LLM prompt routing with optional ML upgrade.
 *
 * ## Routing layers (applied in order)
 *
 * **Layer 1 — Structural signals** (~0.01ms, always):
 *   isInstant, hasImages, hasAgenticSignals, estimatedTokens, conversationDepth
 *   These override ML when the structural evidence is unambiguous.
 *
 * **Layer 2 — ML classification** (~20–50ms, when enabled + warm):
 *   MobileBERT zero-shot NLI classifies the last user message against 10 task-type
 *   hypotheses. The winning label maps to a TaskCategory. Falls back to Layer 3
 *   on timeout or while the model is still warming up.
 *
 * **Layer 3 — Heuristic fallback** (~0.05ms, always available):
 *   Token count, code/math detection, intent prefix matching, script detection,
 *   conversation depth, and complexity score drive a 13-branch decision tree.
 *
 * **Layer 4 — Category-aware model selection**:
 *   Benchmark-proven model lists per TaskCategory beat generic tier selection.
 *   Falls back to tier ordering when no category-specific list is configured.
 *
 * ## Trigger
 *   `model: "auto"` in the request body. All other model values are untouched.
 *
 * ## Usage
 * ```typescript
 * const router = createRouter({
 *   modelTiers: { fast: ['haiku'], balanced: ['sonnet'], powerful: ['opus'] },
 *   modelCategories: {
 *     code_agent: ['kimi-k2.5', 'claude-opus-4-6'],
 *     math_formal: ['glm-4.7', 'kimi-thinking'],
 *   },
 *   ml: { enabled: true, workers: 2, timeoutMs: 50 },
 * });
 *
 * await router.warmup(); // pre-loads MobileBERT in worker threads
 *
 * const decision = await router.route(rawBody, allowedModels, 'auto');
 * // decision.resolvedModel, decision.tier, decision.category, decision.mlUsed
 * ```
 */
export class MegaRouter {
  private readonly config: RouterConfig;
  private readonly thresholds: RouterThresholds;
  private pool: import('./ml/pool.js').MLWorkerPool | null = null;
  private mlEnabled: boolean;

  constructor(config: RouterConfig) {
    this.config = config;
    this.thresholds = buildThresholds(config.thresholds);
    this.mlEnabled = config.ml?.enabled === true;

    if (this.mlEnabled) {
      this._initPool(config.ml!);
    }
  }

  private _initPool(opts: MLOptions): void {
    // Dynamic import so that @huggingface/transformers is truly optional.
    // If the package isn't installed, each worker will emit an init_error
    // and the pool falls back to heuristics silently.
    import('./ml/pool.js')
      .then(({ MLWorkerPool }) => {
        this.pool = new MLWorkerPool({
          size: opts.workers ?? 2,
          timeoutMs: opts.timeoutMs ?? 50,
        });
      })
      .catch(() => {
        this.pool = null;
      });
  }

  /**
   * Pre-warm the ML model in all worker threads.
   * Call once during server startup so the first real request doesn't wait.
   * Resolves when at least one worker is ready, or when timeoutMs is exceeded.
   * No-op if ML is disabled.
   */
  async warmup(timeoutMs = 120_000): Promise<void> {
    if (!this.mlEnabled) return;

    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (this.pool?.isReady) return;
      await new Promise((r) => setTimeout(r, 200));
    }
    // Warmup timed out — workers still loading, heuristics will cover until ready
  }

  /**
   * Route a request using 4 layers: structural → ML → heuristic → model selection.
   *
   * @param rawBody       Raw JSON string from `await c.req.text()`
   * @param allowedModels Models permitted for this API key/org. Empty = all allowed.
   * @param requestedModel The model value from the request (usually "auto")
   */
  async route(
    rawBody: string,
    allowedModels: string[] = [],
    requestedModel = 'auto'
  ): Promise<RoutingDecision> {
    const signals = extractSignals(rawBody);

    // ── Layer 2: ML classification ──────────────────────────────────────────
    if (this.mlEnabled && this.pool) {
      const lastUserMsg = this._extractLastUserMessage(rawBody);
      if (lastUserMsg) {
        const mlResult = await this.pool.classify(lastUserMsg);
        if (mlResult) {
          // Map ML label → category, then apply structural overrides
          const mlCategory = LABEL_CATEGORY_MAP[mlResult.label as keyof typeof LABEL_CATEGORY_MAP]
            ?? 'unknown';
          const { category, tier } = categoryFromML(mlCategory, signals, this.thresholds);

          const selection = selectModel(
            category,
            tier,
            this.config.modelTiers,
            this.config.modelCategories,
            this.config.priorityModels,
            this.config.modelPricing,
            signals.complexity,
            allowedModels
          );

          return {
            tier: selection.tier,
            category,
            confidence: mlResult.score,
            signals,
            requestedModel,
            resolvedModel: selection.model,
            wasDowngraded: selection.wasDowngraded,
            mlUsed: true,
            mlLabel: mlResult.label,
            mlLatency: mlResult.latency,
            mlFromCache: mlResult.fromCache,
          };
        }
      }
    }

    // ── Layer 3: Heuristic fallback ─────────────────────────────────────────
    const { category, tier, confidence } = decideCategory(signals, this.thresholds);
    const selection = selectModel(
      category,
      tier,
      this.config.modelTiers,
      this.config.modelCategories,
      this.config.priorityModels,
      this.config.modelPricing,
      signals.complexity,
      allowedModels
    );

    return {
      tier: selection.tier,
      category,
      confidence,
      signals,
      requestedModel,
      resolvedModel: selection.model,
      wasDowngraded: selection.wasDowngraded,
      mlUsed: false,
    };
  }

  /**
   * Extract the last user message text from a raw JSON body.
   * Returns null if not parseable or no user message found.
   */
  private _extractLastUserMessage(rawBody: string): string | null {
    try {
      const body = JSON.parse(rawBody) as {
        messages?: Array<{ role: string; content: unknown }>;
        prompt?: string;
      };
      if (body.messages && Array.isArray(body.messages)) {
        for (let i = body.messages.length - 1; i >= 0; i--) {
          const m = body.messages[i]!;
          if (m.role === 'user' && typeof m.content === 'string' && m.content.trim()) {
            return m.content.slice(0, 512); // cap at 512 chars for speed
          }
        }
      }
      if (typeof body.prompt === 'string') return body.prompt.slice(0, 512);
    } catch {
      // ignore
    }
    return null;
  }

  /** Extract signals only — for debugging or custom routing logic */
  extractSignals(rawBody: string): RoutingSignals {
    return extractSignals(rawBody);
  }

  /** Decide category from signals — for debugging */
  decideCategory(signals: RoutingSignals): { category: TaskCategory; tier: RoutingTier; confidence: number } {
    return decideCategory(signals, this.thresholds);
  }

  /** Whether ML workers are loaded and ready */
  get mlReady(): boolean {
    return this.pool?.isReady ?? false;
  }

  /** Gracefully shut down worker threads */
  async shutdown(): Promise<void> {
    await this.pool?.shutdown();
  }
}

/**
 * Factory — create and configure a MegaRouter instance.
 * Call once at startup, reuse across requests.
 */
export function createRouter(config: RouterConfig): MegaRouter {
  return new MegaRouter(config);
}
