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

import { t } from "i18next";
import { useMemo } from "react";
import { formatLocale } from "../../lib/locale";
import { useQuery } from "@tanstack/react-query";

import { sequencesApi } from "../../api/sequences";
import type { SiteResponse } from "../../api/types";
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
import { SitesField } from "../sites/SitesField";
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

  const { data: filterOptions } = useQuery({
    queryKey: ["sequence-filter-options", projectId],
    queryFn: () => sequencesApi.getFilterOptions(projectId),
  });
  const names = filterOptions ? speciesLabelMap(filterOptions) : undefined;

  const tagOptions = useMemo(() => {
    const pairs = new Set<string>();
    for (const s of sites ?? []) {
      for (const [k, v] of Object.entries(s.tags ?? {})) {
        if (k.trim() && String(v ?? "").trim()) pairs.add(`${k}:${v}`);
      }
    }
    return [...pairs]
      .sort((a, b) => a.localeCompare(b, formatLocale()))
      .map((pair) => ({ value: pair, label: pair.replace(":", ": ") }));
  }, [sites]);

  const chips: FilterChip[] = [
    ...labelChips(filters.labels, names, (next) => update({ labels: next })),
    ...siteChips(filters.siteIds, buildSiteNameMap(sites), (next) =>
      update({ siteIds: next }),
    ),
    ...(filters.tagPairs ?? []).map((pair) => ({
      key: `tag-${pair}`,
      label: t("dashboard.filter.tagChip", "Tag: {{tag}}", { tag: pair.replace(":", ": ") }),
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
    <ControlField label={t("dashboard.filter.siteTags", "Site tags")}>
      <MultiSelect
        options={tagOptions}
        value={filters.tagPairs ?? []}
        onChange={(tagPairs) => update({ tagPairs })}
        placeholder={t("dashboard.filter.anyTags", "Any tags")}
        searchPlaceholder={t("dashboard.filter.searchTags", "Search tags...")}
        emptyMessage={t("dashboard.filter.noTags", "No site tags.")}
        summary={(n) =>
          t("sites.filter.tagCount", {
            count: n,
            defaultValue_one: "{{count}} tag",
            defaultValue_other: "{{count}} tags",
          })
        }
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
      <ControlField label={t("common.labels", "Labels")}>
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
      <SitesField
        projectId={projectId}
        value={filters.siteIds ?? []}
        onChange={(siteIds) => update({ siteIds })}
      />
      {!tagsUnderMore && siteTags}
      <ControlField label={t("common.dateRange", "Date range")}>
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
