import type { RoutingTier, TaskCategory } from '../types.js';

/**
 * NLI hypothesis labels for zero-shot MobileBERT classification.
 *
 * Each string is the completion of "This text is about ___".
 * Designed to be semantically distinct so the NLI softmax spreads cleanly.
 *
 * 10 labels = 10 forward passes batched in a single classify() call.
 * At MobileBERT INT8 speed (~15ms/pass on CPU), total ≈ 25-40ms.
 *
 * Mapping: label → TaskCategory → RoutingTier
 */
export const ROUTING_LABELS = [
  // ── fast tier labels ──────────────────────────────────────────────────────
  'a trivial one-word or yes-or-no answer',                           // → instant
  'a simple factual question or quick definition lookup',             // → factual
  'casual conversation, small talk or a simple follow-up',            // → general_chat
  'translating text between different human languages',               // → multilingual (fast if short)
  // ── balanced tier labels ──────────────────────────────────────────────────
  'creative writing such as a story, poem or imaginative content',    // → creative
  'writing a software function, script or program from scratch',      // → code_gen
  'applied mathematics, statistics, physics or engineering problems', // → math_applied
  // ── powerful tier labels ──────────────────────────────────────────────────
  'debugging, reviewing or refactoring an existing codebase',         // → code_agent
  'formal mathematical proof or symbolic reasoning',                  // → math_formal
  'multi-step autonomous planning or tool-use task execution',        // → agentic
] as const;

export type RoutingLabel = (typeof ROUTING_LABELS)[number];

/** Maps each NLI label → task category */
export const LABEL_CATEGORY_MAP: Record<RoutingLabel, TaskCategory> = {
  'a trivial one-word or yes-or-no answer':                           'instant',
  'a simple factual question or quick definition lookup':             'factual',
  'casual conversation, small talk or a simple follow-up':            'general_chat',
  'translating text between different human languages':               'multilingual',
  'creative writing such as a story, poem or imaginative content':    'creative',
  'writing a software function, script or program from scratch':      'code_gen',
  'applied mathematics, statistics, physics or engineering problems': 'math_applied',
  'debugging, reviewing or refactoring an existing codebase':         'code_agent',
  'formal mathematical proof or symbolic reasoning':                  'math_formal',
  'multi-step autonomous planning or tool-use task execution':        'agentic',
};

/** Maps each NLI label → default routing tier (used when no category model list configured) */
export const LABEL_TIER_MAP: Record<RoutingLabel, RoutingTier> = {
  'a trivial one-word or yes-or-no answer':                           'fast',
  'a simple factual question or quick definition lookup':             'fast',
  'casual conversation, small talk or a simple follow-up':            'fast',
  'translating text between different human languages':               'fast',
  'creative writing such as a story, poem or imaginative content':    'balanced',
  'writing a software function, script or program from scratch':      'balanced',
  'applied mathematics, statistics, physics or engineering problems': 'balanced',
  'debugging, reviewing or refactoring an existing codebase':         'powerful',
  'formal mathematical proof or symbolic reasoning':                  'powerful',
  'multi-step autonomous planning or tool-use task execution':        'powerful',
};

/** Maps TaskCategory → default RoutingTier (for heuristic + fallback paths) */
export const CATEGORY_TIER_MAP: Record<TaskCategory, RoutingTier> = {
  instant:        'fast',
  factual:        'fast',
  general_chat:   'fast',
  multilingual:   'balanced',
  creative:       'balanced',
  code_gen:       'balanced',
  math_applied:   'balanced',
  code_agent:     'powerful',
  math_formal:    'powerful',
  agentic:        'powerful',
  long_ctx:       'powerful',
  vision:         'powerful',
  cost_sensitive: 'fast',
  unknown:        'balanced',
};

/** Model to use for zero-shot classification (cached by @huggingface/transformers) */
export const ML_MODEL_ID = 'Xenova/mobilebert-uncased-mnli';
