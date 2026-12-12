/**
 * Active filter chips for the Insights pages.
 *
 * Mirrors the chip row used by the verify tabs, but driven by a generic
 * list of `{ key, label, onRemove }` entries because each insights page
 * has its own filter shape. Pages compose their chips from the helpers
 * exported below, then pass them in alongside an `onClearAll` callback
 * that resets data filters while leaving display-mode controls (sort,
 * density, view mode, base layer, etc.) untouched.
 */

import { X } from "lucide-react";
import { Badge } from "../ui/badge";
import type { FilterChip } from "../../lib/filter-chips";

interface InsightsFilterChipsProps {
  chips: FilterChip[];
  onClearAll: () => void;
}

export function InsightsFilterChips({
  chips,
  onClearAll,
}: InsightsFilterChipsProps) {
  if (chips.length === 0) return null;

  return (
    <div className="flex items-center gap-2 flex-wrap">
      {chips.map((chip) => (
        <Badge
          key={chip.key}
          variant="secondary"
          className="text-xs gap-1 pr-1"
        >
          {chip.label}
          <button
            type="button"
            onClick={chip.onRemove}
            className="ml-0.5 rounded-full hover:bg-black/10 p-0.5"
            aria-label={`Remove filter: ${chip.label}`}
          >
            <X className="h-3 w-3" />
          </button>
        </Badge>
      ))}
      <button
        type="button"
        onClick={onClearAll}
        className="text-xs text-muted-foreground hover:text-foreground transition-colors"
      >
        Clear all
      </button>
    </div>
  );
}

/**
 * Card every Insights filter bar wears.
 *
 * Owns the card styling and, more importantly, where the chip row sits:
 * inside the card, under the controls, the way the verify tabs already
 * do it. Left to each page, the chips ended up as a sibling floating
 * below the bar on five pages and inside it everywhere else.
 *
 * Bars pass their controls as `children` and the page's chips through.
 */
export function InsightsFilterBarShell({
  chips,
  onClearAll,
  children,
}: {
  chips: FilterChip[];
  onClearAll: () => void;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded-lg border bg-card pt-2 pb-3 px-3 space-y-4">
      {children}
      <InsightsFilterChips chips={chips} onClearAll={onClearAll} />
    </div>
  );
}
