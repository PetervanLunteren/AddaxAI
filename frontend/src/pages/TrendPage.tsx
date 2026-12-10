/**
 * Trend page: the observation rate over time, with its uncertainty.
 *
 * The site is the sampling unit. Each site gets its own rate, and the
 * chart draws the mean of those rates per week or month with a 95%
 * confidence band (backend: `get_rate_trend` in `crud/rate_trend.py`).
 * The same statistic per species is the Species rates page.
 *
 * Lines chooses what a line is: the labels in the filter summed, one
 * line per species in one chart, or one chart per species. AddaxAI
 * Connect has the same page with the same statistic. Keep the two in
 * step.
 *
 * The frame, the filters and the download are `RatePageLayout`. Lines and
 * the period size are this page's own controls. They share the fifth cell
 * of the filter bar, like View and Density on the Deployment timeline.
 */

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useParams } from "react-router-dom";

import { sequencesApi } from "../api/sequences";
import { statisticsApi, type TrendPeriodSize } from "../api/statistics";
import { FilterField } from "../components/dashboard/ExploreFilterBar";
import { PlotExplainer } from "../components/plots/PlotExplainer";
import { RatePageLayout } from "../components/plots/RatePageLayout";
import { RateTrendChart, type NamedTrendSeries } from "../components/plots/RateTrendChart";
import { Callout } from "../components/ui/callout";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "../components/ui/select";
import { ROVERO_MARSHALL_2009, SWEETAPPLE_HICKLING_2024 } from "../lib/rate-references";
import { DATA_CSV, IMAGE_PNG } from "../components/plots/DownloadMenu";
import { saveChartPng, useDrawnChart } from "../lib/chart-image";
import {
  downloadFileName,
  saveCsv,
  trendPeriodsCsv,
  type FileDates,
  type RateCsvScope,
} from "../lib/insights-csv";
import { persistSetting, readSetting } from "../lib/local-settings";
import { speciesLabelMap } from "../lib/species-name-mode";
import { useChartColors } from "../lib/theme";
import { useExploreFilters } from "./dashboard/useExploreFilters";

type Lines = "summed" | "species" | "charts";
const LINES: { value: Lines; label: string }[] = [
  { value: "summed", label: "Summed" },
  { value: "species", label: "Per species" },
  { value: "charts", label: "One chart per species" },
];
const TREND_SETTINGS = "addaxai:trend";

// More lines than this cannot be told apart. The backend refuses them
// too (MAX_SPECIES_LINES in crud/rate_trend.py).
const MAX_SPECIES_LINES = 4;

function storedLines(): Lines {
  const stored = readSetting(TREND_SETTINGS, "lines");
  return LINES.some((l) => l.value === stored) ? (stored as Lines) : "summed";
}

export function TrendPage() {
  const { projectId } = useParams<{ projectId: string }>();
  const id = projectId as string;
  const explore = useExploreFilters(id);
  const { scope } = explore;

  // Until the user picks one, the backend chooses week or month from
  // the span of the data.
  const [picked, setPicked] = useState<TrendPeriodSize>();

  const [lines, setLinesState] = useState<Lines>(storedLines);
  const setLines = (next: Lines) => {
    setLinesState(next);
    persistSetting(TREND_SETTINGS, next, "lines");
  };
  // Same query as the filter bar's, so this is a cache hit.
  const { data: filterOptions } = useQuery({
    queryKey: ["sequence-filter-options", id],
    queryFn: () => sequencesApi.getFilterOptions(id),
  });
  const labelNames = filterOptions ? speciesLabelMap(filterOptions) : {};

  // A line per species needs one to four of them. With more the page says
  // so instead of drawing a part of the selection. The label filter turns
  // "every label ticked" into no filter at all, so no filter counts as
  // every label of the project: a project of two species draws two lines.
  // Undefined until the project's labels are known.
  const perSpecies = lines !== "summed";
  const lineLabelIds =
    scope.labelTaxonomyIds ?? (filterOptions ? Object.keys(labelNames) : undefined);
  const canDraw =
    !perSpecies ||
    (lineLabelIds !== undefined &&
      lineLabelIds.length >= 1 &&
      lineLabelIds.length <= MAX_SPECIES_LINES);
  const waitingForLabels = perSpecies && lineLabelIds === undefined;
  // The request names the labels of the lines, also where the filter is empty.
  const requestScope = perSpecies ? { ...scope, labelTaxonomyIds: lineLabelIds } : scope;

  const { data, isLoading, error } = useQuery({
    queryKey: ["statistics", "rate-trend", id, requestScope, picked, perSpecies],
    queryFn: () => statisticsApi.getRateTrend(id, requestScope, picked, perSpecies),
    enabled: explore.ready && !explore.noSiteMatch && canDraw,
  });
  const series: NamedTrendSeries[] = (data?.series ?? []).map((s) => ({
    labelId: s.label_taxonomy_id,
    name: s.label_taxonomy_id === null ? null : (labelNames[s.label_taxonomy_id] ?? s.label_taxonomy_id),
    periods: s.periods,
  }));
  // The chart while one is drawn, so "Image (PNG)" is offered only then.
  const [chart, chartRef] = useDrawnChart();
  const chartColors = useChartColors();

  const periodSize: TrendPeriodSize =
    picked ?? (data?.granularity === "month" ? "month" : "week");

  return (
    <RatePageLayout
      projectId={id}
      title="Trend"
      subtitle="Observation rate over time, with its uncertainty"
      explore={explore}
      dates={data && { first: data.first_date, last: data.last_date }}
      error={error}
      downloads={[
        ...(canDraw && series[0]?.periods.length
          ? [
              {
                label: DATA_CSV,
                save: (fileScope: RateCsvScope, dates: FileDates) =>
                  saveCsv(
                    `trend-${periodSize}`,
                    trendPeriodsCsv(
                      series.map((s) => ({ label: s.name ?? "", periods: s.periods })),
                      fileScope,
                    ),
                    dates,
                  ),
              },
            ]
          : []),
        // Only while one chart is drawn: not on the single-week or empty
        // states, and not with a chart per species.
        ...(chart
          ? [
              {
                label: IMAGE_PNG,
                save: (_scope: RateCsvScope, dates: FileDates) =>
                  saveChartPng(
                    chart,
                    chartColors.card,
                    downloadFileName(`trend-${periodSize}`, "png", dates),
                  ),
              },
            ]
          : []),
      ]}
      filterExtra={
        // Two controls sharing one grid cell, each keeping its own label,
        // like View and Density on the Deployment timeline: the bar stays
        // at five cells.
        <div className="flex gap-2">
          <div className="min-w-0 flex-1">
            <FilterField label="Lines">
              <Select value={lines} onValueChange={(v) => setLines(v as Lines)}>
                {/* The filter bar's other controls are h-9; the shared trigger
                    defaults to min-h-10. Same fix as the Deployment timeline.
                    A long option is cut off on one line instead of wrapping. */}
                <SelectTrigger className="h-9 min-h-9 [&>span]:truncate">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {LINES.map((l) => (
                    <SelectItem key={l.value} value={l.value}>
                      {l.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </FilterField>
          </div>
          <div className="w-24 shrink-0">
            <FilterField label="Period">
              <Select value={periodSize} onValueChange={(v) => setPicked(v as TrendPeriodSize)}>
                <SelectTrigger className="h-9 min-h-9">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="week">Weekly</SelectItem>
                  <SelectItem value="month">Monthly</SelectItem>
                </SelectContent>
              </Select>
            </FilterField>
          </div>
        </div>
      }
      explainer={
        <PlotExplainer
          plotKey="trend"
          what={
            <p>
              Each site gets its own observation rate. A line is the average
              of those site rates per week or month, and the band shows how sure
              that average is: with more sites, or sites that agree, the band is
              narrower. Lines chooses what a line is: Summed draws one line for
              every label in the filter together, Per species draws a line for
              each of up to four species, and One chart per species gives each
              its own chart and scale, for a rare species next to a common one. Hover a point for its dates, its 95% confidence interval
              and the number of sites behind it. An observation counts
              individuals: each event's confirmed count, or the AI's count where
              not yet confirmed. A trap night is one day a camera was active.
              The average of the site rates differs from the single rate on the
              dashboard when sites ran for different lengths of time: here every
              site weighs the same. The rate is an index of how many animals
              there are, not a count of them: it can track density closely
              (Rovero & Marshall 2009), but it also rises and falls with how
              active animals are, for example between seasons.
            </p>
          }
          how={
            <p>
              Per site, rate = observations / trap_nights, shown in the unit
              chosen under View &gt; Rate unit. A site with effort and no
              observations is a rate of zero. Then mean and standard deviation
              across the n sites, and 95% confidence interval = mean ± t × SD /
              √n, with t from Student's distribution for n − 1 degrees of
              freedom, the method of New Zealand's camera trap catch index
              (Sweetapple & Hickling 2024). The lower bound stops at zero. A site counts in a week or
              month when it was active on at least 80% of its days, so a camera
              that started or stopped partway does not distort the period. A
              period without such a site is a gap, not a zero, and so is a week
              or month the date range cuts short. Deployments without a site are
              left out. With few sites the interval is wide and rough. Read the
              number of sites next to it.
            </p>
          }
          references={[ROVERO_MARSHALL_2009, SWEETAPPLE_HICKLING_2024]}
        />
      }
    >
      {canDraw || waitingForLabels ? (
        <RateTrendChart
          series={series}
          isLoading={isLoading || waitingForLabels}
          periodSize={periodSize}
          separate={lines === "charts"}
          chartRef={chartRef}
        />
      ) : (
        <Callout variant="info">
          Pick one to four species to draw a line for each, or set Lines to Summed.
        </Callout>
      )}
    </RatePageLayout>
  );
}

export default TrendPage;
