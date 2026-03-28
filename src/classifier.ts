import type { RoutingSignals, RoutingTier, RouterThresholds, TaskCategory } from './types.js';
import { CATEGORY_TIER_MAP } from './ml/labels.js';

const DEFAULT_THRESHOLDS: RouterThresholds = {
  fastMaxTokens:      250,
  powerfulMinTokens:  3000,
  heavyCodeTokens:    1000,
  deepConversation:   10,
  longCtxTokens:      8000,
};

/**
 * Merge user-provided threshold overrides with defaults.
 */
export function buildThresholds(overrides?: Partial<RouterThresholds>): RouterThresholds {
  if (!overrides) return DEFAULT_THRESHOLDS;
  return { ...DEFAULT_THRESHOLDS, ...overrides };
}

/**
 * Multi-factor task category classifier.
 *
 * Decision priority (top-to-bottom, first match wins):
 *
 *  1. INSTANT       — body so short it can only be a trivial query
 *  2. LONG_CTX      — estimated tokens > longCtxTokens
 *  3. VISION        — multimodal image input detected
 *  4. AGENTIC       — tools + agentic step-language
 *  5. MATH_FORMAL   — Unicode math symbols + formal-math taskType
 *  6. CODE_AGENT    — code detected + deep conversation (reviewing existing code)
 *  7. CODE_GEN      — taskType=coding or code keywords without deep conversation
 *  8. MATH_APPLIED  — math symbols without formal indicators
 *  9. MULTILINGUAL  — non-Latin dominant script
 * 10. CREATIVE      — taskType=creative
 * 11. FACTUAL       — taskType=factual/summarization
 * 12. GENERAL_CHAT  — short, shallow, no special signals
 * 13. UNKNOWN       — default fallback
 *
 * Returns the category, the default tier for that category, and a confidence score.
 */
export function decideCategory(
  signals: RoutingSignals,
  thresholds: RouterThresholds
): { category: TaskCategory; tier: RoutingTier; confidence: number } {

  const {
    estimatedTokens,
    hasCode,
    hasMath,
    taskType,
    script,
    conversationDepth,
    hasImages,
    hasTools,
    complexity,
    isInstant,
    hasAgenticSignals,
  } = signals;

  const {
    fastMaxTokens,
    powerfulMinTokens,
    heavyCodeTokens,
    deepConversation,
    longCtxTokens,
  } = thresholds;

  // ── 1. INSTANT ─────────────────────────────────────────────────────────────
  // Body is so tiny it can only be a one-liner lookup.
  if (isInstant) {
    return { category: 'instant', tier: 'fast', confidence: 0.95 };
  }

  // ── 2. LONG_CTX ────────────────────────────────────────────────────────────
  // Very long input → needs a model with large context window.
  if (estimatedTokens > longCtxTokens) {
    return { category: 'long_ctx', tier: 'powerful', confidence: 0.93 };
  }

  // ── 3. VISION ──────────────────────────────────────────────────────────────
  // Image input → must route to a vision-capable model.
  if (hasImages) {
    return { category: 'vision', tier: 'powerful', confidence: 0.97 };
  }

  // ── 4. AGENTIC ─────────────────────────────────────────────────────────────
  // Tool use with multi-step language = autonomous agent task.
  if (hasAgenticSignals) {
    return { category: 'agentic', tier: 'powerful', confidence: 0.90 };
  }

  // ── 5. MATH_FORMAL ─────────────────────────────────────────────────────────
  // Math symbols AND long body → likely formal proof or olympiad-level problem.
  if (hasMath && estimatedTokens > powerfulMinTokens) {
    return { category: 'math_formal', tier: 'powerful', confidence: 0.88 };
  }

  // ── 6. CODE_AGENT ──────────────────────────────────────────────────────────
  // Code in body + deep conversation = debugging/reviewing existing codebase.
  if (hasCode && conversationDepth > deepConversation) {
    return { category: 'code_agent', tier: 'powerful', confidence: 0.87 };
  }

  // Also code_agent if the body is very long with code (large codebase review).
  if (hasCode && estimatedTokens > powerfulMinTokens) {
    return { category: 'code_agent', tier: 'powerful', confidence: 0.85 };
  }

  // ── 7. CODE_GEN ─────────────────────────────────────────────────────────────
  // Explicit coding taskType or code keywords in a non-deep conversation.
  if (taskType === 'coding' || hasCode) {
    // Large code gen → powerful, small → balanced
    const tier: RoutingTier = estimatedTokens > heavyCodeTokens ? 'powerful' : 'balanced';
    return { category: 'code_gen', tier, confidence: 0.85 };
  }

  // ── 8. MATH_APPLIED ─────────────────────────────────────────────────────────
  // Math symbols without the heavy formal indicators → applied / stats.
  if (hasMath) {
    // If deep conversation or long body → powerful; else balanced.
    const tier: RoutingTier =
      (conversationDepth > deepConversation || estimatedTokens > powerfulMinTokens)
        ? 'powerful'
        : 'balanced';
    return { category: 'math_applied', tier, confidence: 0.82 };
  }

  // ── 9. MULTILINGUAL ─────────────────────────────────────────────────────────
  // Non-Latin dominant script → needs a multilingual-strong model.
  if (script !== 'latin') {
    return { category: 'multilingual', tier: 'balanced', confidence: 0.80 };
  }
  // Also explicit translation taskType.
  if (taskType === 'translation') {
    // Short translation → fast; long → balanced.
    const tier: RoutingTier = estimatedTokens < fastMaxTokens ? 'fast' : 'balanced';
    return { category: 'multilingual', tier, confidence: 0.82 };
  }

  // ── 10. CREATIVE ────────────────────────────────────────────────────────────
  if (taskType === 'creative') {
    return { category: 'creative', tier: 'balanced', confidence: 0.80 };
  }

  // ── 11. FACTUAL ─────────────────────────────────────────────────────────────
  if (taskType === 'factual' || taskType === 'summarization') {
    // Long factual → balanced; short → fast.
    const tier: RoutingTier = estimatedTokens < fastMaxTokens ? 'fast' : 'balanced';
    return { category: 'factual', tier, confidence: 0.82 };
  }

  // ── 12. GENERAL_CHAT ─────────────────────────────────────────────────────────
  // Short, shallow, no special signals → general chat, use a fast model.
  if (estimatedTokens < fastMaxTokens && conversationDepth <= 3) {
    return { category: 'general_chat', tier: 'fast', confidence: 0.70 };
  }

  // Deep or medium-length general chat → balanced.
  if (conversationDepth <= deepConversation && estimatedTokens < powerfulMinTokens) {
    // Nudge by complexity: high complexity → powerful.
    const tier: RoutingTier = complexity >= 0.6 ? 'powerful' : 'balanced';
    return { category: 'general_chat', tier, confidence: 0.60 };
  }

  // Deep conversation → powerful (long multi-turn context).
  if (conversationDepth > deepConversation) {
    return { category: 'general_chat', tier: 'powerful', confidence: 0.70 };
  }

  // ── 13. UNKNOWN ─────────────────────────────────────────────────────────────
  // High complexity → powerful; medium → balanced; low → fast.
  if (complexity >= 0.6) return { category: 'unknown', tier: 'powerful', confidence: 0.50 };
  if (complexity >= 0.3) return { category: 'unknown', tier: 'balanced', confidence: 0.50 };
  return { category: 'unknown', tier: 'fast', confidence: 0.40 };
}

/**
 * Map an ML NLI label → task category and derive the tier.
 * Used when the ML pool returns a classification.
 *
 * @param mlCategory  The TaskCategory from LABEL_CATEGORY_MAP
 * @param signals     Heuristic signals for context (token count, depth, etc.)
 * @param thresholds  Routing thresholds
 */
export function categoryFromML(
  mlCategory: TaskCategory,
  signals: RoutingSignals,
  thresholds: RouterThresholds
): { category: TaskCategory; tier: RoutingTier } {
  // Override with hard structural signals that ML might miss
  if (signals.isInstant) return { category: 'instant', tier: 'fast' };
  if (signals.estimatedTokens > thresholds.longCtxTokens) return { category: 'long_ctx', tier: 'powerful' };
  if (signals.hasImages)         return { category: 'vision',   tier: 'powerful' };
  if (signals.hasAgenticSignals) return { category: 'agentic',  tier: 'powerful' };

  // Trust the ML label for the category; derive tier from category map,
  // but override with code_agent if we see both code + deep conversation.
  if ((mlCategory === 'code_gen') && signals.hasCode && signals.conversationDepth > thresholds.deepConversation) {
    return { category: 'code_agent', tier: 'powerful' };
  }

  const tier = CATEGORY_TIER_MAP[mlCategory];
  return { category: mlCategory, tier };
}

// Re-export for backward compatibility with selector.ts
export { CATEGORY_TIER_MAP };
