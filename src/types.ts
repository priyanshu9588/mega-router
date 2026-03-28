export type RoutingTier = 'fast' | 'balanced' | 'powerful';

/**
 * 13-category task taxonomy for multi-factor routing.
 *
 * Categories are ordered from cheapest to most expensive by default resource usage:
 *   instant / factual / cost_sensitive → fast models
 *   general_chat / creative / multilingual → balanced models
 *   code_gen / math_applied → balanced or powerful
 *   code_agent / math_formal / agentic / long_ctx / vision → powerful models
 */
export type TaskCategory =
  | 'instant'        // One-line answer: yes/no, single word, trivial definition
  | 'factual'        // Facts, definitions, quick lookup (slightly longer than instant)
  | 'general_chat'   // Casual conversation, follow-ups, simple questions
  | 'creative'       // Stories, poetry, scripts, imaginative writing
  | 'multilingual'   // Non-Latin script input or explicit translation
  | 'code_gen'       // Write a function / program / script
  | 'math_applied'   // Statistics, physics, engineering math
  | 'code_agent'     // Debug, review, refactor existing code (needs context reasoning)
  | 'math_formal'    // Proofs, symbolic math, olympiad, theorem verification
  | 'agentic'        // Multi-step planning, tool use, autonomous task chains
  | 'long_ctx'       // Very long documents or codebases (>8k estimated tokens)
  | 'vision'         // Image analysis or multimodal input
  | 'cost_sensitive' // User explicitly requests cheap/fast response
  | 'unknown';       // Fallback — use tier-based heuristics

export type TaskType =
  | 'coding'
  | 'creative'
  | 'analysis'
  | 'factual'
  | 'summarization'
  | 'translation'
  | 'unknown';

export type Script = 'latin' | 'cjk' | 'arabic' | 'cyrillic';

export interface RoutingSignals {
  /** Estimated total token count (rawBody.length / 4) */
  estimatedTokens: number;
  /** Detected code blocks or code-related keywords */
  hasCode: boolean;
  /** Detected Unicode math symbols */
  hasMath: boolean;
  /** Task type detected from last user message prefix */
  taskType: TaskType;
  /** Dominant writing script in first 200 chars */
  script: Script;
  /** Number of "role" fields = number of messages in conversation */
  conversationDepth: number;
  /** Detected image_url or image type in messages */
  hasImages: boolean;
  /** Detected tools/functions field */
  hasTools: boolean;
  /**
   * Composite complexity score (0–1).
   * Combines token length, code, math, tools, and conversation depth signals.
   * Used as a secondary tie-breaker when category confidence is low.
   */
  complexity: number;
  /**
   * True when the query is almost certainly trivially short:
   * < 15 estimated tokens, no code, no math, shallow conversation.
   */
  isInstant: boolean;
  /**
   * True when the request shows multi-step agentic intent:
   * tools field present AND either deep conversation or explicit step language.
   */
  hasAgenticSignals: boolean;
}

export interface RoutingDecision {
  /** Selected model tier */
  tier: RoutingTier;
  /** Task category determined by the classifier */
  category: TaskCategory;
  /** Confidence in the routing decision (0–1) */
  confidence: number;
  /** Raw signals extracted from the request body */
  signals: RoutingSignals;
  /** The model value the client originally sent ("auto") */
  requestedModel: string;
  /** The resolved canonical model ID */
  resolvedModel: string;
  /** True if we had to fall to a lower tier because no allowed model matched */
  wasDowngraded: boolean;
  /** True if the ML classifier was used (false = heuristics fallback) */
  mlUsed: boolean;
  /** The NLI label the ML model picked (only set when mlUsed=true) */
  mlLabel?: string;
  /** How long the ML inference took in ms (only set when mlUsed=true and not from cache) */
  mlLatency?: number;
  /** True if the result was served from the in-process cache */
  mlFromCache?: boolean;
}

export interface RouterThresholds {
  /** Max estimated tokens to qualify for the fast tier (default: 250) */
  fastMaxTokens: number;
  /** Min estimated tokens to force the powerful tier (default: 3000) */
  powerfulMinTokens: number;
  /** Token count above which coding tasks go to powerful instead of balanced (default: 1000) */
  heavyCodeTokens: number;
  /** Conversation depth above which we force powerful tier (default: 10) */
  deepConversation: number;
  /** Token count triggering long-context category (default: 8000) */
  longCtxTokens: number;
}

export interface MLOptions {
  /**
   * Enable ML-based classification using @huggingface/transformers.
   * Falls back to heuristics if the model is loading or times out.
   * Requires @huggingface/transformers to be installed.
   * Default: false
   */
  enabled: boolean;
  /** Number of worker threads to spawn (1–4). Default: 2 */
  workers?: number;
  /**
   * Max ms to wait for the ML result before falling back to heuristics.
   * Default: 50ms
   */
  timeoutMs?: number;
}

export interface RouterConfig {
  /** Ordered lists of model IDs per tier (first = most preferred) */
  modelTiers: {
    fast: string[];
    balanced: string[];
    powerful: string[];
  };
  /**
   * Per-category model preference lists (optional).
   * When a task category is detected, the first allowed model from this list wins.
   * Falls back to modelTiers[tier] when category is not configured or no allowed model matches.
   *
   * Category model lists may draw from any tier — categories override tier boundaries.
   * For example, code_agent can prefer a fast-tier model that happens to excel at coding.
   */
  modelCategories?: Partial<Record<TaskCategory, string[]>>;
  /**
   * Pinned "go-to" model per category — always tried first if the API key allows it.
   * Overrides the category list ordering. One model ID per category.
   *
   * Use case: you want code_gen to always prefer claude-sonnet-4-6 unless it's
   * not in the API key's allowed list, regardless of benchmark ordering.
   */
  priorityModels?: Partial<Record<TaskCategory, string>>;
  /**
   * Model pricing: model ID → approximate input cost per 1M tokens (USD).
   *
   * Used for cost-aware routing: when the classifier's confidence is high and
   * complexity is LOW (< 0.4), the selector prefers cheaper models within the
   * category list instead of using pure benchmark ordering.
   *
   * When complexity is HIGH, benchmark ordering wins (pay more for better results).
   *
   * If not provided, selection is purely benchmark-ordered (no cost awareness).
   */
  modelPricing?: Record<string, number>;
  /** Optional overrides for classification thresholds */
  thresholds?: Partial<RouterThresholds>;
  /** ML-powered classification options */
  ml?: MLOptions;
}
