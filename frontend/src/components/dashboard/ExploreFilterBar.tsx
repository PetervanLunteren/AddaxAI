/**
 * Filter bar for the dashboard's Explore tab, and for the Insights pages
 * that share its filters (Trend, Species rates): labels, sites, site tags
 * and date range. A page can add its own display controls, in the bar
 * (`barExtra`) or under More (`moreExtra`), e.g. the Trend page's lines
 * and period.
 *
 * Labels are picked in the same taxonomy tree modal as on the Counts,
 * Labels and Map pages, and starts the same way: every label ticked. A
 * whole family, a hand-picked set like "livestock", one species, or
 * everything except people are all one control.
 *
 * Controlled: the page owns the values (in the URL) through
 * `useExploreFilters`.
 */

import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";

import { sequencesApi } from "../../api/sequences";
import type { SiteResponse } from "../../api/types";
import { useNoSiteDeployments } from "../../hooks/useNoSiteDeployments";
import { buildSiteOptions } from "../../lib/site-filter-options";
import { speciesLabelMap } from "../../lib/species-name-mode";
import type {
  ExploreFilterPatch,
  ExploreFilters,
} from "../../pages/dashboard/useExploreFilters";
import {
  buildSiteNameMap,
  dateChips,
  labelChips,
  siteChips,
  type FilterChip,
} from "../../lib/filter-chips";
import { LabelFilterField } from "../verify/LabelFilterField";
import { ControlBar, ControlField } from "../ui/control-bar";
import { DateRangePicker } from "../ui/date-range-picker";
import { MultiSelect } from "../ui/multi-select";

interface ExploreFilterBarProps {
  projectId: string;
  filters: ExploreFilters;
  /** Sites the cards count: the picked ones, narrowed by the tags. The
   *  label tree counts the same sites, so its numbers match the cards. */
  scopeSiteIds: string[] | undefined;
  sites: SiteResponse[] | undefined;
  update: (patch: ExploreFilterPatch) => void;
  clearAll: () => void;
  /** The page's own control in the bar, after Date range: one
   *  `ControlField`. */
  barExtra?: React.ReactNode;
  /** The page's own controls under More, each a `ControlField`. */
  moreExtra?: React.ReactNode;
}

export function ExploreFilterBar({
  projectId,
  filters,
  scopeSiteIds,
  sites,
  update,
  clearAll,
  barExtra,
  moreExtra,
}: ExploreFilterBarProps) {
  const { data: noSite } = useNoSiteDeployments(projectId);

  const { data: filterOptions } = useQuery({
    queryKey: ["sequence-filter-options", projectId],
    queryFn: () => sequencesApi.getFilterOptions(projectId),
  });
  const names = filterOptions ? speciesLabelMap(filterOptions) : undefined;

  const siteOptions = useMemo(
    () => buildSiteOptions(sites, noSite?.count ?? 0),
    [sites, noSite],
  );
  const tagOptions = useMemo(() => {
    const pairs = new Set<string>();
    for (const s of sites ?? []) {
      for (const [k, v] of Object.entries(s.tags ?? {})) {
        if (k.trim() && String(v ?? "").trim()) pairs.add(`${k}:${v}`);
      }
    }
    return [...pairs]
      .sort((a, b) => a.localeCompare(b))
      .map((pair) => ({ value: pair, label: pair.replace(":", ": ") }));
  }, [sites]);

  const chips: FilterChip[] = [
    ...labelChips(filters.labels, names, (next) => update({ labels: next })),
    ...siteChips(filters.siteIds, buildSiteNameMap(sites), (next) =>
      update({ siteIds: next }),
    ),
    ...(filters.tagPairs ?? []).map((pair) => ({
      key: `tag-${pair}`,
      label: `Tag: ${pair.replace(":", ": ")}`,
      onRemove: () =>
        update({ tagPairs: filters.tagPairs!.filter((p) => p !== pair) }),
    })),
    ...dateChips(
      filters.dateFrom,
      filters.dateTo,
      () => update({ dateFrom: undefined }),
      () => update({ dateTo: undefined }),
    ),
  ];

  const siteTags = (
    <ControlField label="Site tags">
      <MultiSelect
        options={tagOptions}
        value={filters.tagPairs ?? []}
        onChange={(tagPairs) => update({ tagPairs })}
        placeholder="Any tags"
        searchPlaceholder="Search tags..."
        emptyMessage="No site tags."
        summary={(n) => `${n} tag${n > 1 ? "s" : ""}`}
      />
    </ControlField>
  );
  // The bar holds five cells. A page control in the bar takes the place
  // of Site tags, the least used of the four filters, which then goes
  // under More with the rest.
  const tagsUnderMore = barExtra !== undefined;
  const more = tagsUnderMore ? (
    <>
      {siteTags}
      {moreExtra}
    </>
  ) : (
    moreExtra
  );

  return (
    <ControlBar
      chips={chips}
      onClearAll={clearAll}
      more={more}
      moreActiveCount={tagsUnderMore && filters.tagPairs?.length ? 1 : 0}
    >
      <ControlField label="Labels">
        <LabelFilterField
          projectId={projectId}
          value={filters.labels}
          onChange={(labels) => update({ labels })}
          scope={{
            siteIds: scopeSiteIds,
            dateFrom: filters.dateFrom,
            dateTo: filters.dateTo,
          }}
        />
      </ControlField>
      <ControlField label="Sites">
        <MultiSelect
          options={siteOptions}
          value={filters.siteIds ?? []}
          onChange={(siteIds) => update({ siteIds })}
          placeholder="All sites"
          searchPlaceholder="Search sites..."
          emptyMessage="No sites found."
          summary={(n) => `${n} site${n > 1 ? "s" : ""}`}
        />
      </ControlField>
      {!tagsUnderMore && siteTags}
      <ControlField label="Date range">
        <DateRangePicker
          from={filters.dateFrom}
          to={filters.dateTo}
          onChange={({ from, to }) => update({ dateFrom: from, dateTo: to })}
        />
      </ControlField>
      {barExtra}
    </ControlBar>
  );
}
