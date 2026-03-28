import type { RoutingTier, RouterConfig, TaskCategory } from './types.js';

export interface SelectionResult {
  model: string;
  tier: RoutingTier;
  wasDowngraded: boolean;
}

const TIER_ORDER: RoutingTier[] = ['powerful', 'balanced', 'fast'];

/**
 * Select the best allowed model for the given category and tier.
 *
 * Selection priority (top-down, first match wins):
 *
 * 1. **Priority model** — if `priorityModels[category]` is set and the API key
 *    allows it, return immediately. This is the user's pinned "go-to" model.
 *
 * 2. **Category model list** (price-aware):
 *    - If `modelPricing` is provided AND complexity < 0.4 (simple task):
 *      sort the category list by price ascending → pick cheapest allowed model.
 *    - Otherwise: use benchmark ordering (first = best benchmark).
 *
 * 3. **Tier-based fallback** — preferred → lower → higher tiers.
 *
 * 4. **Absolute fallback** — first allowed model or first fast-tier model.
 *
 * @param category        Task category from the classifier
 * @param preferredTier   Tier decided by the classifier
 * @param modelTiers      Model ID lists per tier (from RouterConfig)
 * @param modelCategories Per-category model preference lists (optional)
 * @param priorityModels  Pinned model per category (optional)
 * @param modelPricing    Cost per 1M input tokens per model (optional)
 * @param complexity      Complexity score (0–1) from signal extraction
 * @param allowedModels   Models this API key/org is permitted to use.
 *                        Empty array = all models allowed (no restriction).
 */
export function selectModel(
  category: TaskCategory,
  preferredTier: RoutingTier,
  modelTiers: RouterConfig['modelTiers'],
  modelCategories: RouterConfig['modelCategories'],
  priorityModels: RouterConfig['priorityModels'],
  modelPricing: RouterConfig['modelPricing'],
  complexity: number,
  allowedModels: string[]
): SelectionResult {
  const noRestriction = allowedModels.length === 0;

  const isAllowed = (model: string) =>
    noRestriction || allowedModels.includes(model);

  const resolveTier = (model: string): RoutingTier => {
    for (const t of TIER_ORDER) {
      if (modelTiers[t].includes(model)) return t;
    }
    return preferredTier;
  };

  const findInList = (list: readonly string[]): string | null => {
    for (const m of list) {
      if (isAllowed(m)) return m;
    }
    return null;
  };

  const findInTier = (tier: RoutingTier): string | null =>
    findInList(modelTiers[tier]);

  // ── Step 1: Priority model ─────────────────────────────────────────────────
  // Pinned model for this category — always wins if allowed.
  if (priorityModels) {
    const priority = priorityModels[category];
    if (priority && isAllowed(priority)) {
      return { model: priority, tier: resolveTier(priority), wasDowngraded: false };
    }
  }

  // ── Step 2: Category model list (price-aware) ─────────────────────────────
  if (modelCategories) {
    const categoryList = modelCategories[category];
    if (categoryList && categoryList.length > 0) {
      // If we have pricing data AND the task is simple → prefer cheapest allowed model
      if (modelPricing && complexity < 0.4) {
        const allowedInCategory = categoryList.filter(isAllowed);
        if (allowedInCategory.length > 0) {
          // Sort by price ascending (cheapest first); unknown price → Infinity (last)
          allowedInCategory.sort((a, b) =>
            (modelPricing[a] ?? Infinity) - (modelPricing[b] ?? Infinity)
          );
          const cheapest = allowedInCategory[0]!;
          return { model: cheapest, tier: resolveTier(cheapest), wasDowngraded: false };
        }
      } else {
        // High complexity → pure benchmark ordering (first in list = best benchmark)
        const found = findInList(categoryList);
        if (found) {
          return { model: found, tier: resolveTier(found), wasDowngraded: false };
        }
      }
    }
  }

  // ── Step 3: Tier-based fallback ────────────────────────────────────────────
  const preferredIdx = TIER_ORDER.indexOf(preferredTier);

  // 3a. Try preferred tier
  const preferred = findInTier(preferredTier);
  if (preferred) {
    return { model: preferred, tier: preferredTier, wasDowngraded: false };
  }

  // 3b. Try lower tiers (downgrade: powerful → balanced → fast)
  for (let i = preferredIdx + 1; i < TIER_ORDER.length; i++) {
    const found = findInTier(TIER_ORDER[i]!);
    if (found) {
      return { model: found, tier: TIER_ORDER[i]!, wasDowngraded: true };
    }
  }

  // 3c. Try higher tiers (upgrade: less preferred but better than nothing)
  for (let i = 0; i < preferredIdx; i++) {
    const found = findInTier(TIER_ORDER[i]!);
    if (found) {
      return { model: found, tier: TIER_ORDER[i]!, wasDowngraded: false };
    }
  }

  // ── Step 4: Absolute fallback ──────────────────────────────────────────────
  const fallback =
    allowedModels[0] ??
    modelTiers.fast[0] ??
    modelTiers.balanced[0] ??
    modelTiers.powerful[0] ??
    'unknown';

  return { model: fallback, tier: 'fast', wasDowngraded: true };
}
