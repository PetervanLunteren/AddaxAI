/**
 * Find similar: the crops that look most like one example.
 *
 * A focused view of the Labels grid. The search hands back the example
 * and a list ranked by similarity. The view shows the ones still without
 * a verdict, most similar first, and a slider sets how many: a count
 * down the ranked list, not a similarity score. A score cannot be
 * compared between examples (a stump gives thousands of near-identical
 * matches, a moving animal a wide spread), so the user finds the point
 * where the matches turn wrong by looking at them.
 *
 * The example is its own nearest look-alike, so it is the first card
 * until it gets its verdict, and then it leaves like any other. The
 * picture in the view's bar is what stays.
 */

import type { DetectionSummary } from "../api/types";

/** The slider: how many cards the view shows. */
export const SIMILAR_COUNT_MIN = 25;
export const SIMILAR_COUNT_MAX = 500;
export const SIMILAR_COUNT_STEP = 25;
export const SIMILAR_COUNT_DEFAULT = 50;

/** How many look-alikes one search loads: twice the slider's maximum,
 *  and the most the endpoint hands back. Acted cards are replaced from
 *  this list, so a pass through a few hundred needs no second search. */
export const SIMILAR_FETCH_LIMIT = 1000;

/** The cards still waiting for a verdict, example first, in rank order. */
export function similarOpen(
  anchor: DetectionSummary,
  results: DetectionSummary[],
): DetectionSummary[] {
  return [anchor, ...results].filter((d) => !d.verified);
}

/**
 * Whether a new search could bring in cards the list no longer has.
 *
 * True when the open cards cannot fill the slider's count and the last
 * search came back full, so more may lie beyond what was loaded. A search
 * that came back short has handed over everything there is.
 */
export function similarNeedsRefill(
  open: number,
  count: number,
  loadedResults: number,
): boolean {
  return open < count && loadedResults >= SIMILAR_FETCH_LIMIT;
}
