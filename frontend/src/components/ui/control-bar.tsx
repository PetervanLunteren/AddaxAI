/**
 * The bar of controls above a page's content: filters and display
 * choices in one row, the rest under More, and the active filters as
 * chips underneath.
 *
 * The bar owns the layout only: the card, the grid, the labels, the More
 * popover and the chip row. The page owns the controls, their state and
 * their data, and decides which go in the bar and which under More. The
 * rules are in FRONTEND_CONVENTIONS.md, "Control bar".
 */

import { t } from "i18next";
import { SlidersHorizontal, X } from "lucide-react";

import type { FilterChip } from "../../lib/filter-chips";
import { Badge } from "./badge";
import { Button } from "./button";
import { Popover, PopoverContent, PopoverTrigger } from "./popover";

/** One labelled control, in the bar or under More. */
export function ControlField({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <label className="text-xs font-medium text-muted-foreground">{label}</label>
      {children}
    </div>
  );
}

interface ControlBarProps {
  /** The controls in the bar, each a `ControlField`. With More, at most
   *  five cells: a sixth would start a second row in a wide window. */
  children: React.ReactNode;
  /** The controls under More, each a `ControlField`. Without it there is
   *  no More button. */
  more?: React.ReactNode;
  /** How many filters under More are set, shown on the button. Display
   *  choices do not count. */
  moreActiveCount?: number;
  /** The active filters. Display choices have no chip. */
  chips: FilterChip[];
  /** Resets the filters, and leaves the display choices alone. */
  onClearAll: () => void;
}

export function ControlBar({
  children,
  more,
  moreActiveCount = 0,
  chips,
  onClearAll,
}: ControlBarProps) {
  return (
    <div className="rounded-lg border bg-card pt-2 pb-3 px-3 space-y-4">
      {/* Five columns need a window of 1280 px: below that a cell is too
          narrow for a three-way toggle or a date range. */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
        {children}
        {more && <More activeCount={moreActiveCount}>{more}</More>}
      </div>
      <Chips chips={chips} onClearAll={onClearAll} />
    </div>
  );
}

function More({
  activeCount,
  children,
}: {
  activeCount: number;
  children: React.ReactNode;
}) {
  return (
    // A cell like the others. The empty label keeps the button on the
    // line of the controls.
    <ControlField label={" "}>
      <Popover>
        <PopoverTrigger asChild>
          <Button
            variant="outline"
            size="sm"
            className="h-9 w-full justify-start text-sm font-normal"
          >
            <SlidersHorizontal className="text-muted-foreground" />
            {t("common.more", "More")}
            {activeCount > 0 && (
              <span className="ml-auto rounded-full bg-primary px-1.5 py-0.5 text-xs text-primary-foreground">
                {activeCount}
              </span>
            )}
          </Button>
        </PopoverTrigger>
        <PopoverContent
          // More is the last cell, so the popover opens towards the bar.
          align="end"
          className="w-80 space-y-4"
          // A select or multi-select inside opens in a portal of its own.
          // A click in there is not a click outside this popover.
          onInteractOutside={(e) => {
            const target = e.target as HTMLElement | null;
            if (target?.closest?.("[data-radix-popper-content-wrapper]")) {
              e.preventDefault();
            }
          }}
        >
          {children}
        </PopoverContent>
      </Popover>
    </ControlField>
  );
}

function Chips({ chips, onClearAll }: { chips: FilterChip[]; onClearAll: () => void }) {
  if (chips.length === 0) return null;

  return (
    <div className="flex flex-wrap items-center gap-2">
      {chips.map((chip) => (
        <Badge key={chip.key} variant="secondary" className="gap-1 pr-1 text-xs">
          {chip.label}
          <button
            type="button"
            onClick={chip.onRemove}
            className="ml-0.5 rounded-full p-0.5 hover:bg-black/10"
            aria-label={t("controlBar.removeFilter", "Remove filter: {{filter}}", { filter: chip.label })}
          >
            <X className="h-3 w-3" />
          </button>
        </Badge>
      ))}
      <button
        type="button"
        onClick={onClearAll}
        className="text-xs text-muted-foreground transition-colors hover:text-foreground"
      >
        {t("common.clearAll", "Clear all")}
      </button>
    </div>
  );
}
