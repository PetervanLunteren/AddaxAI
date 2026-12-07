/**
 * The rows a user ticked in a table, for actions on many rows at once.
 *
 * The set survives filter, sort and search changes, so rows the filter
 * hides stay selected: a page that acts on the selection must count and
 * name what it will touch from the set, not from what is on screen. The
 * header checkbox only flips the rows the filter shows (`setMany` with
 * their ids). A page clears the selection once its action has started or
 * succeeded, so the bar disappears.
 *
 * Shared by every table with row selection, with `SelectAllCheckbox` and
 * `TableSelectionBar` (`components/ui/`). The same three pieces as in
 * AddaxAI Connect.
 */

import { useCallback, useState } from "react";

export function useBulkSelection<K = string>() {
  const [selected, setSelected] = useState<Set<K>>(new Set());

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
