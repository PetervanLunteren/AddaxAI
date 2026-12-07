/**
 * The header checkbox of a table with row selection (`useBulkSelection`).
 *
 * Checked when every row on screen is selected, half when only some are.
 * It selects or clears the rows on screen only, and leaves rows the
 * current filter hides as they are.
 */

import { Checkbox } from "./checkbox";

interface SelectAllCheckboxProps<K> {
  /** The ids of the rows the current filter shows. */
  visibleIds: K[];
  selected: Set<K>;
  onToggle: (ids: K[], on: boolean) => void;
  /** What a screen reader says, e.g. "Select all deployments". */
  ariaLabel: string;
}

export function SelectAllCheckbox<K>({
  visibleIds,
  selected,
  onToggle,
  ariaLabel,
}: SelectAllCheckboxProps<K>) {
  const all = visibleIds.length > 0 && visibleIds.every((id) => selected.has(id));
  const some = visibleIds.some((id) => selected.has(id));
  return (
    <Checkbox
      aria-label={ariaLabel}
      checked={all}
      indeterminate={some && !all}
      disabled={visibleIds.length === 0}
      onCheckedChange={(on) => onToggle(visibleIds, on)}
    />
  );
}
