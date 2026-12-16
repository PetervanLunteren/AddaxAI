/**
 * The chips of a control bar: one per active filter, with a cross that
 * removes it.
 *
 * Every page has its own filter shape, so a page builds its list from
 * the helpers below and hands it to `ControlBar`, which draws the row.
 * Display choices (sort, density, view mode) have no chip.
 */

import { t } from "i18next";
import { NO_SITE_SENTINEL } from "./filter-url";
import { NO_SITE_LABEL } from "./site-filter-options";

export interface FilterChip {
  key: string;
  label: string;
  onRemove: () => void;
}

/** Build a {site_id -> name} map. The NO_SITE sentinel is always
 *  mapped so chips display "(no site)" the same way the multi-select
 *  does, even if the user is sharing a URL across projects. */
export function buildSiteNameMap(
  sites: { id: string; name: string }[] | undefined,
): Record<string, string> {
  const map: Record<string, string> = { [NO_SITE_SENTINEL]: NO_SITE_LABEL };
  for (const s of sites ?? []) map[s.id] = s.name;
  return map;
}

/** One chip per site when ≤ 2 are selected, else a single "N sites" chip. */
export function siteChips(
  siteIds: string[] | undefined,
  siteNames: Record<string, string>,
  setSiteIds: (next: string[]) => void,
): FilterChip[] {
  if (!siteIds?.length) return [];
  if (siteIds.length <= 2) {
    return siteIds.map((id) => ({
      key: `site-${id}`,
      label: t("filterChip.site", "Site: {{name}}", { name: siteNames[id] ?? id }),
      onRemove: () => setSiteIds(siteIds.filter((s) => s !== id)),
    }));
  }
  return [
    {
      key: "sites",
      label: t("common.siteCount", {
        count: siteIds.length,
        defaultValue_one: "{{count}} site",
        defaultValue_other: "{{count}} sites",
      }),
      onRemove: () => setSiteIds([]),
    },
  ];
}

/** From / To chips for a date range. Either or both may be set. */
export function dateChips(
  dateFrom: string | null | undefined,
  dateTo: string | null | undefined,
  onClearFrom: () => void,
  onClearTo: () => void,
): FilterChip[] {
  const out: FilterChip[] = [];
  if (dateFrom) {
    out.push({
      key: "date-from",
      label: t("filterChip.from", "From: {{date}}", { date: dateFrom }),
      onRemove: onClearFrom,
    });
  }
  if (dateTo) {
    out.push({
      key: "date-to",
      label: t("filterChip.to", "To: {{date}}", { date: dateTo }),
      onRemove: onClearTo,
    });
  }
  return out;
}

/** One chip per label when ≤ 2 are selected, else a single "N labels" chip. */
export function labelChips(
  labels: string[] | undefined,
  displayLabels: Record<string, string> | undefined,
  setLabels: (next: string[]) => void,
): FilterChip[] {
  if (!labels?.length) return [];
  if (labels.length <= 2) {
    return labels.map((id) => ({
      key: `label-${id}`,
      // A label the project no longer has (its last box was relabelled
      // while the filter was on) has no name. Same words as the Labels
      // field, never the internal id.
      label: displayLabels?.[id] ?? t("common.labelCount", {
        count: 1,
        defaultValue_one: "{{count}} label",
        defaultValue_other: "{{count}} labels",
      }),
      onRemove: () => setLabels(labels.filter((s) => s !== id)),
    }));
  }
  return [
    {
      key: "labels",
      label: t("common.labelCount", {
        count: labels.length,
        defaultValue_one: "{{count}} label",
        defaultValue_other: "{{count}} labels",
      }),
      onRemove: () => setLabels([]),
    },
  ];
}
