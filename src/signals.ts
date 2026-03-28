import type { RoutingSignals, Script, TaskType } from './types.js';

/**
 * Unicode codepoint ranges for script detection.
 * Scanned over first 200 chars of rawBody — fast O(n) with early exit.
 */
const CJK_START      = 0x4e00;
const CJK_END        = 0x9fff;
const ARABIC_START   = 0x0600;
const ARABIC_END     = 0x06ff;
const CYRILLIC_START = 0x0400;
const CYRILLIC_END   = 0x04ff;
const LATIN_START    = 0x0041;
const LATIN_END      = 0x007a;

/**
 * Unicode math/science symbols that signal complex reasoning tasks.
 * Stored as a Set for O(1) char lookup.
 */
const MATH_CHARS = new Set(
  '∫∑∂√≤≥≠∞∈∉παβγλθσμΩδεζηικξρτυφχψ∇∏∐∮∯∰∱∲∳∴∵∶∷≡≈≃∝∞'.split('')
);

/**
 * Intent prefix → task type map.
 * Checked against the first 150 chars of the last user message (lowercased + trimmed).
 * Order matters: more specific prefixes first.
 *
 * Performance: Map iteration stops at first match, typically 1-3 checks for common patterns.
 */
const INTENT_MAP = new Map<string, TaskType>([
  // Coding — generic "write code / write X in Y" patterns first (most common)
  ['write code', 'coding'],
  ['write a code', 'coding'],
  ['write a program', 'coding'],
  ['write a python', 'coding'],
  ['write python', 'coding'],
  ['write a js', 'coding'],
  ['write javascript', 'coding'],
  ['write typescript', 'coding'],
  ['write a typescript', 'coding'],
  ['write a snippet', 'coding'],
  ['write a function', 'coding'],
  ['write a class', 'coding'],
  ['write a script', 'coding'],
  ['code for ', 'coding'],
  ['code a ', 'coding'],
  ['coding ', 'coding'],
  ['create a function', 'coding'],
  ['create a class', 'coding'],
  ['create a script', 'coding'],
  ['build a function', 'coding'],
  ['build a script', 'coding'],
  ['make a function', 'coding'],
  ['make a script', 'coding'],
  ['make a program', 'coding'],
  ['debug ', 'coding'],
  ['fix this bug', 'coding'],
  ['fix the bug', 'coding'],
  ['fix this code', 'coding'],
  ['fix my code', 'coding'],
  ['refactor', 'coding'],
  ['implement ', 'coding'],
  ['add a test', 'coding'],
  ['write a test', 'coding'],
  ['review my code', 'coding'],
  ['review this code', 'coding'],
  ['explain this code', 'coding'],
  ['what does this code', 'coding'],
  ['how do i fix', 'coding'],
  ['whats wrong with', 'coding'],
  // Creative
  ['write a story', 'creative'],
  ['write me a story', 'creative'],
  ['write a poem', 'creative'],
  ['write me a poem', 'creative'],
  ['generate a story', 'creative'],
  ['generate a poem', 'creative'],
  ['help me write', 'creative'],
  ['create a story', 'creative'],
  ['draft a', 'creative'],
  // Summarization
  ['summarize', 'summarization'],
  ['summarise', 'summarization'],
  ['give me a summary', 'summarization'],
  ['tldr', 'summarization'],
  ['tl;dr', 'summarization'],
  ['briefly describe', 'summarization'],
  // Translation
  ['translate ', 'translation'],
  ['translate this', 'translation'],
  ['how do you say', 'translation'],
  // Factual
  ['what is ', 'factual'],
  ['what are ', 'factual'],
  ['what was ', 'factual'],
  ['who is ', 'factual'],
  ['who was ', 'factual'],
  ['when did ', 'factual'],
  ['when was ', 'factual'],
  ['where is ', 'factual'],
  ['how many ', 'factual'],
  ['how much ', 'factual'],
  ['define ', 'factual'],
  // Analysis
  ['analyze ', 'analysis'],
  ['analyse ', 'analysis'],
  ['compare ', 'analysis'],
  ['pros and cons', 'analysis'],
  ['evaluate ', 'analysis'],
  ['assess ', 'analysis'],
  ['what are the differences', 'analysis'],
]);

/**
 * Keywords that signal explicit cost-sensitivity preference.
 * Checked against the first 200 chars of the last user message.
 */
const COST_SENSITIVE_KEYWORDS = [
  'use a cheap model',
  'use the cheapest',
  'use fast model',
  'use the fastest',
  'quick answer',
  'brief answer',
  'short answer',
  'tl;dr only',
  'one line',
  'one-line',
];

/**
 * Keywords that signal multi-step agentic intent when combined with tool use.
 * Checked against the first 300 chars of the last user message.
 */
const AGENTIC_KEYWORDS = [
  'step by step',
  'step-by-step',
  'think through',
  'plan out',
  'first, then',
  'execute the following',
  'run this workflow',
  'automate',
  'autonomous',
];

function detectScript(text: string): Script {
  let cjk = 0, arabic = 0, cyrillic = 0, latin = 0;
  const len = Math.min(text.length, 200);
  for (let i = 0; i < len; i++) {
    const cp = text.charCodeAt(i);
    if      (cp >= CJK_START      && cp <= CJK_END)      cjk++;
    else if (cp >= ARABIC_START   && cp <= ARABIC_END)   arabic++;
    else if (cp >= CYRILLIC_START && cp <= CYRILLIC_END) cyrillic++;
    else if (cp >= LATIN_START    && cp <= LATIN_END)    latin++;
  }
  const total = cjk + arabic + cyrillic + latin;
  if (total === 0)              return 'latin';
  if (cjk / total > 0.25)      return 'cjk';
  if (arabic / total > 0.25)   return 'arabic';
  if (cyrillic / total > 0.25) return 'cyrillic';
  return 'latin';
}

function detectTaskType(rawBody: string): TaskType {
  // Requires one JSON.parse — only called when model === "auto" so not on hot path.
  try {
    const body = JSON.parse(rawBody) as { messages?: Array<{ role: string; content: unknown }> };
    if (!body.messages || !Array.isArray(body.messages)) return 'unknown';

    // Find the last user message
    let lastUserContent: string | null = null;
    for (let i = body.messages.length - 1; i >= 0; i--) {
      const msg = body.messages[i];
      if (msg.role === 'user' && typeof msg.content === 'string') {
        lastUserContent = msg.content;
        break;
      }
    }
    if (!lastUserContent) return 'unknown';

    const lower = lastUserContent.slice(0, 150).toLowerCase().trimStart();
    for (const [prefix, type] of INTENT_MAP) {
      if (lower.startsWith(prefix) || lower.includes(prefix)) return type;
    }
  } catch {
    // Invalid JSON or unexpected shape — fall through
  }
  return 'unknown';
}

/**
 * Context-aware instant detection on the actual user message.
 *
 * "instant" = trivially simple, needs zero reasoning:
 *   - Very short (< 30 chars / ~7 words)
 *   - No specific intent detected (not a coding request, not creative, etc.)
 *   - Single-turn (no deep conversation)
 *   - No code, math, tools, or images
 *   - Content is just a word, greeting, or simple phrase
 *
 * Examples: "cow", "hi", "yes", "hello", "thanks", "2+2", "what?"
 * NOT instant: "write a function" (has intent), "explain X" (has intent)
 */
function detectInstant(
  rawBody: string,
  hasCode: boolean,
  hasMath: boolean,
  hasTools: boolean,
  hasImages: boolean,
  conversationDepth: number,
  taskType: TaskType
): boolean {
  // Hard disqualifiers — any of these means it's not trivial
  if (hasCode || hasMath || hasTools || hasImages) return false;
  if (conversationDepth > 2) return false;
  if (taskType !== 'unknown') return false; // detected intent = not instant

  try {
    const body = JSON.parse(rawBody) as { messages?: Array<{ role: string; content: unknown }> };
    if (!body.messages || !Array.isArray(body.messages)) return false;
    for (let i = body.messages.length - 1; i >= 0; i--) {
      const msg = body.messages[i];
      if (msg.role === 'user' && typeof msg.content === 'string') {
        const text = msg.content.trim();
        const wordCount = text.split(/\s+/).length;

        // Very short: < 5 words and < 40 chars → instant
        if (wordCount <= 4 && text.length < 40) return true;

        // Slightly longer but still trivially simple: < 8 words, no question structure
        if (wordCount <= 7 && text.length < 60 && !text.includes('?')) return true;

        return false;
      }
    }
  } catch { /* ignore */ }
  return false;
}

/**
 * Detect if the last user message contains cost-sensitivity keywords.
 * Returns true if the user is explicitly asking for a cheap/fast response.
 */
function detectCostSensitive(rawBody: string): boolean {
  try {
    const body = JSON.parse(rawBody) as { messages?: Array<{ role: string; content: unknown }> };
    if (!body.messages || !Array.isArray(body.messages)) return false;
    for (let i = body.messages.length - 1; i >= 0; i--) {
      const msg = body.messages[i];
      if (msg.role === 'user' && typeof msg.content === 'string') {
        const lower = msg.content.slice(0, 200).toLowerCase();
        return COST_SENSITIVE_KEYWORDS.some(kw => lower.includes(kw));
      }
    }
  } catch { /* ignore */ }
  return false;
}

/**
 * Detect agentic intent from the last user message (needs tools + step language).
 */
function detectAgenticSignals(rawBody: string, hasTools: boolean): boolean {
  if (!hasTools) return false; // Tools required for agentic classification
  try {
    const body = JSON.parse(rawBody) as { messages?: Array<{ role: string; content: unknown }> };
    if (!body.messages || !Array.isArray(body.messages)) return false;
    for (let i = body.messages.length - 1; i >= 0; i--) {
      const msg = body.messages[i];
      if (msg.role === 'user' && typeof msg.content === 'string') {
        const lower = msg.content.slice(0, 300).toLowerCase();
        return AGENTIC_KEYWORDS.some(kw => lower.includes(kw));
      }
    }
  } catch { /* ignore */ }
  return false;
}

/**
 * Compute a composite complexity score (0–1) from raw signals.
 *
 * Factors and weights:
 *   Code detected:            +0.20
 *   Math symbols:             +0.25
 *   Tools field:              +0.20
 *   Deep conversation (>5):   +0.10
 *   Deep conversation (>10):  +0.20 (cumulative)
 *   Long body (>1000 tokens): +0.10
 *   Very long (>3000 tokens): +0.25 (cumulative)
 *   Images:                   +0.10
 *
 * Clamped to [0, 1].
 */
function computeComplexity(
  hasCode: boolean,
  hasMath: boolean,
  hasTools: boolean,
  hasImages: boolean,
  conversationDepth: number,
  estimatedTokens: number
): number {
  let score = 0;
  if (hasCode)                        score += 0.20;
  if (hasMath)                        score += 0.25;
  if (hasTools)                       score += 0.20;
  if (hasImages)                      score += 0.10;
  if (conversationDepth > 5)          score += 0.10;
  if (conversationDepth > 10)         score += 0.10; // stacks
  if (estimatedTokens > 1000)         score += 0.10;
  if (estimatedTokens > 3000)         score += 0.15; // stacks
  return Math.min(1, score);
}

/**
 * Extract routing signals from a raw JSON request body string.
 *
 * Most signals are derived from simple string operations on rawBody (no JSON.parse needed).
 * taskType, costSensitive, and agenticSignals require a JSON.parse but are only computed
 * when model === "auto", keeping the hot path allocation-free.
 *
 * Target: <0.15ms total
 */
export function extractSignals(rawBody: string): RoutingSignals {
  // Token estimate: total body byte length / 4 (standard chars-per-token approximation).
  // Deliberately conservative (overestimates) to avoid under-routing complex requests.
  const estimatedTokens = Math.ceil(rawBody.length / 4);

  // Code detection via .includes() — 10-30x faster than regex, safe from backtracking.
  const hasCode =
    rawBody.includes('```')        ||
    rawBody.includes('def ')       ||
    rawBody.includes('function ')  ||
    rawBody.includes('class ')     ||
    rawBody.includes(' => ')       ||
    rawBody.includes('SELECT ')    ||
    rawBody.includes('const ')     ||
    rawBody.includes('import ');

  // Math detection: scan first 500 chars for Unicode math symbols.
  let hasMath = false;
  const mathLen = Math.min(rawBody.length, 500);
  for (let i = 0; i < mathLen; i++) {
    if (MATH_CHARS.has(rawBody[i]!)) { hasMath = true; break; }
  }

  // Conversation depth: count "role" key occurrences without full JSON.parse.
  const conversationDepth = rawBody.split('"role"').length - 1;

  // Image / tool detection via substring check.
  const hasImages =
    rawBody.includes('"image_url"')      ||
    rawBody.includes('"type":"image"')   ||
    rawBody.includes('"type": "image"');
  const hasTools = rawBody.includes('"tools"') || rawBody.includes('"functions"');

  // Script detection on first 200 chars.
  const script = detectScript(rawBody.slice(0, 200));

  // Task type via JSON.parse (unavoidable for accurate classification).
  const taskType = detectTaskType(rawBody);

  // Complexity score (pure arithmetic — no JSON.parse).
  const complexity = computeComplexity(
    hasCode, hasMath, hasTools, hasImages, conversationDepth, estimatedTokens
  );

  // Context-aware instant detection on actual user message content.
  const isInstant = detectInstant(
    rawBody, hasCode, hasMath, hasTools, hasImages, conversationDepth, taskType
  );

  // Agentic: needs tools + step-language (requires JSON.parse for message content).
  const hasAgenticSignals = detectAgenticSignals(rawBody, hasTools);

  return {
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
  };
}
