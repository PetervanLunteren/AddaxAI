/**
 * The bar above a table while rows are selected (`useBulkSelection`).
 *
 * It says how many rows are selected and offers to clear the selection.
 * The page passes its action buttons as children, so the bar knows
 * nothing about what a table can do. Not the floating bar of the Labels
 * grids (`components/verify/BulkActionBar`), which belongs to cards.
 */

import type { ReactNode } from "react";

import { Button } from "./button";

interface TableSelectionBarProps {
  selected: number;
  total: number;
  /** Plural noun, e.g. "deployments". */
  noun: string;
  onClear: () => void;
  /** The actions on the selection, as small outline buttons. */
  children: ReactNode;
}

export function TableSelectionBar({
  selected,
  total,
  noun,
  onClear,
  children,
}: TableSelectionBarProps) {
  return (
    <div className="mb-3 flex flex-wrap items-center gap-3 rounded-md border bg-muted/40 p-3">
      <span className="text-sm font-medium">
        {selected} of {total} {noun} selected
      </span>
      <div className="ml-auto flex flex-wrap items-center gap-2">
        {children}
        <Button variant="ghost" size="sm" onClick={onClear}>
          Clear selection
        </Button>
      </div>
    </div>
  );
}
