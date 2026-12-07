/**
 * The rows a user ticked in a table, for actions on many rows at once.
 *
 * A selection holds visible rows only: what you see is what you act on. A
 * row that a filter or a search hides, or that is deleted, leaves the
 * selection and does not come back when the filter is cleared. Gmail and
 * GitHub do the same. Sorting changes nothing. A page clears the selection
 * once its action has started or succeeded, so the bar disappears.
 *
 * Until 2026-12-07 hidden rows stayed selected and an action ran on them
 * unseen, with only a count on the button to say so.
 *
 * Shared by every table with row selection, with `SelectAllCheckbox` and
 * `TableSelectionBar` (`components/ui/`).
 */

import { useCallback, useEffect, useState } from "react";

/** `selected` without the ids that are not in `visible`; the same set when
 *  nothing is dropped, so React sees no change. */
export function keepVisible<K>(selected: Set<K>, visible: readonly K[]): Set<K> {
  const shown = new Set(visible);
  const kept = [...selected].filter((id) => shown.has(id));
  return kept.length === selected.size ? selected : new Set(kept);
}

/** `visibleIds`: the ids of the rows the table shows now, in any order. Pass
 *  a memoised array, or the selection is pruned on every render. */
export function useBulkSelection<K = string>(visibleIds: readonly K[]) {
  const [selected, setSelected] = useState<Set<K>>(new Set());

  useEffect(() => {
    setSelected((prev) => keepVisible(prev, visibleIds));
  }, [visibleIds]);

  const toggle = useCallback((id: K) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

  const setMany = useCallback((ids: K[], on: boolean) => {
    setSelected((prev) => {
      const next = new Set(prev);
      for (const id of ids) {
        if (on) next.add(id);
        else next.delete(id);
      }
      return next;
    });
  }, []);

  const clear = useCallback(() => setSelected(new Set()), []);

  return { selected, toggle, setMany, clear };
}
