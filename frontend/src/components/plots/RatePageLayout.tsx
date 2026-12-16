/**
 * The frame the Trend and Species rates pages share: the page header
 * with its Download CSV button, the banners, the Explore tab's filter
 * bar, and "About this view" under the page's one chart or table.
 *
 * One component so the two pages cannot drift. Both take the site as the
 * sampling unit and both read the Explore tab's filters from the URL, so
 * a link from Explore lands on the same selection on either page.
 */

import { t } from "i18next";
import { useQuery } from "@tanstack/react-query";

import { sequencesApi } from "../../api/sequences";
import { useNoSiteDeployments } from "../../hooks/useNoSiteDeployments";
import { wideSpan } from "../../lib/date-span";
import { getSpeciesNameMode } from "../../lib/species-name-mode";
import { rateCsvScope, type FileDates, type RateCsvScope } from "../../lib/insights-csv";
import type { useExploreFilters } from "../../pages/dashboard/useExploreFilters";
import { ExploreFilterBar } from "../dashboard/ExploreFilterBar";
import { PageHeader } from "../layout/PageHeader";
import { MissingDatesBanner } from "../dashboard/MissingDatesWarning";
import { WideSpanNotice } from "../dashboard/WideSpanNotice";
import { NoSiteBanner } from "../deployments/NoSiteBanner";
import { Callout } from "../ui/callout";
import { DownloadMenu } from "./DownloadMenu";
import { buildSiteNameMap } from "../../lib/filter-chips";

export interface RateDownload {
  id: string;
  label: string;
  save: (scope: RateCsvScope, dates: FileDates) => void;
}

/**
 * Label names for a CSV, under the names the user chose to see. Not
 * `speciesLabelMap`: that one shows a detector class in the language of
 * the app, and a file is the same in every language.
 */
export function csvLabelNames(
  options:
    | { common_labels?: Record<string, string>; scientific_labels?: Record<string, string> }
    | undefined,
): Record<string, string> {
  const names =
    getSpeciesNameMode() === "scientific" ? options?.scientific_labels : options?.common_labels;
  return names ?? {};
}

interface RatePageLayoutProps {
  projectId: string;
  title: string;
  subtitle: string;
  explore: ReturnType<typeof useExploreFilters>;
  /** First and last day with effort in scope, from the page's response. */
  dates: { first: string | null; last: string | null } | undefined;
  /** The page's request failed. Shown instead of the view: an empty
   *  chart or table would read as "no data". */
  error: Error | null;
  /** What the download menu offers right now. Each item gets the file's
   *  scope (the filters as text) and its dates when it is chosen. An
   *  empty list disables the icon. */
  downloads: RateDownload[];
  /** The page's own controls, passed on to `ExploreFilterBar`: one in
   *  the bar, the rest under More. */
  barExtra?: React.ReactNode;
  moreExtra?: React.ReactNode;
  /** The page's `PlotExplainer`. */
  explainer: React.ReactNode;
  /** The page's one chart or table. */
  children: React.ReactNode;
}

export function RatePageLayout({
  projectId,
  title,
  subtitle,
  explore,
  dates,
  error,
  downloads,
  barExtra,
  moreExtra,
  explainer,
  children,
}: RatePageLayoutProps) {
  const { scope } = explore;
  const { data: noSite } = useNoSiteDeployments(projectId);
  // Same query as the filter bar's, so this is a cache hit.
  const { data: filterOptions } = useQuery({
    queryKey: ["sequence-filter-options", projectId],
    queryFn: () => sequencesApi.getFilterOptions(projectId),
  });

  const tooWide = wideSpan(dates?.first, dates?.last);

  const save = (download: RateDownload) => {
    const fileScope = rateCsvScope({
      dateFrom: scope.dateFrom,
      dateTo: scope.dateTo,
      firstDate: dates?.first,
      lastDate: dates?.last,
      siteIds: scope.siteIds,
      siteNames: buildSiteNameMap(explore.sites),
      labelIds: scope.labelTaxonomyIds,
      labelNames: csvLabelNames(filterOptions),
    });
    download.save(fileScope, { from: fileScope.dateFrom, to: fileScope.dateTo });
  };

  return (
    <div className="min-h-screen">
      <PageHeader
        title={title}
        subtitle={subtitle}
        actions={
          <DownloadMenu
            items={downloads.map((d) => ({ id: d.id, label: d.label, onSelect: () => save(d) }))}
          />
        }
      />

      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-6">
        <NoSiteBanner
          projectId={projectId}
          count={noSite?.count ?? 0}
          reason={t("plots.ratePage.noSite", "They have no site to count them under, so they are left out here.")}
        />
        <MissingDatesBanner projectId={projectId} />
        <ExploreFilterBar
          projectId={projectId}
          filters={explore.filters}
          scopeSiteIds={scope.siteIds}
          sites={explore.sites}
          update={explore.update}
          clearAll={explore.clearAll}
          barExtra={barExtra}
          moreExtra={moreExtra}
        />

        {explore.noSiteMatch ? (
          <Callout variant="info">
            {t("dashboard.filter.noSiteMatch", "No site has these tags. Pick other sites or tags to see results.")}
          </Callout>
        ) : !explore.ready ? (
          <p className="text-sm text-muted-foreground">{t("common.loading", "Loading...")}</p>
        ) : error ? (
          <Callout variant="error">{t("plots.ratePage.failed", "Could not load this page: {{reason}}", { reason: error.message })}</Callout>
        ) : tooWide ? (
          // A corrupt capture year: the backend sends the two dates and
          // no rows, so the view itself would only say it is empty.
          <div className="rounded-lg border bg-card p-16">
            <WideSpanNotice span={tooWide} className="mx-auto max-w-md" />
          </div>
        ) : (
          children
        )}

        {explainer}
      </main>
    </div>
  );
}
