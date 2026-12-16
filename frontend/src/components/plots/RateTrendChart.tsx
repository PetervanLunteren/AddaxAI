/**
 * The Trend page's chart: the mean of the site rates per week or month,
 * with a 95% confidence band, in the plain box an Insights page puts its
 * one chart in. The page header says what it is and "About this view"
 * says how it is computed, so the box carries no title of its own.
 *
 * One line for the labels in scope summed, or one line per species, in
 * one chart or in a chart each. A chart each gives every species its own
 * y axis, for a rare species next to a common one.
 */

import { t } from "i18next";
import type { TrendPeriod, TrendPeriodSize } from "../../api/statistics";
import { formatRate, rateFromPer100, rateLabel } from "../../lib/trap-night-rate";
import type { DrawnChartRef } from "../../lib/chart-image";
import { getSpeciesColor, useSpeciesColorsVersion } from "../../utils/species-colors";
import { TrendLineChart, type TrendLine } from "./TrendLineChart";

/** A line of the chart with the name it is shown under. */
export interface NamedTrendSeries {
  /** The label the line is of, or null for the summed line. */
  labelId: string | null;
  /** The name of that label, or null for the summed line. */
  name: string | null;
  periods: TrendPeriod[];
}

interface RateTrendChartProps {
  series: NamedTrendSeries[];
  isLoading: boolean;
  periodSize: TrendPeriodSize;
  /** A chart per series instead of all lines in one chart. */
  separate?: boolean;
  /** The Chart.js instance while one chart is drawn, for the PNG download. */
  chartRef?: DrawnChartRef;
}

/** The backend's rates are per 100 trap nights; the chart is in the
 *  user's rate unit. A missing value stays missing. */
const scaled = (value: number | null) => (value === null ? null : rateFromPer100(value));

function tooltipLines(period: TrendPeriod, name: string | null): string[] {
  const sites = t("common.siteCount", {
    count: period.n_sites,
    defaultValue_one: "{{count}} site",
    defaultValue_other: "{{count}} sites",
  });
  if (period.mean === null) return [];
  const lines = [
    t("trend.tooltip.rate", "{{name}}: {{rate}} {{unit}}", {
      name: name ?? t("trend.tooltip.mean", "Mean"),
      rate: formatRate(rateFromPer100(period.mean)),
      unit: rateLabel(),
    }),
  ];
  if (period.ci_low !== null && period.ci_high !== null) {
    lines.push(
      t("trend.tooltip.interval", "95% CI: {{low}} to {{high}}", {
        low: formatRate(rateFromPer100(period.ci_low)),
        high: formatRate(rateFromPer100(period.ci_high)),
      }),
    );
  }
  return [...lines, sites];
}

function Message({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex h-[28rem] items-center justify-center">
      <p className="max-w-md text-center text-muted-foreground">{children}</p>
    </div>
  );
}

export function RateTrendChart({
  series,
  isLoading,
  periodSize,
  separate = false,
  chartRef,
}: RateTrendChartProps) {
  // Repaint when the project's species colours arrive.
  useSpeciesColorsVersion();
  // Effort is the same for every line, so one line answers for all.
  const periods = series[0]?.periods ?? [];
  const hasMean = periods.some((p) => p.mean !== null);

  // A species has the colour it has everywhere in the app. The summed
  // line is teal ink, as one line always is.
  const lineOf = (s: NamedTrendSeries): TrendLine => ({
    label: s.name ?? t("trend.chart.meanRate", "Mean rate"),
    values: s.periods.map((p) => scaled(p.mean)),
    band: {
      label: t("trend.chart.interval", "95% confidence interval"),
      low: s.periods.map((p) => scaled(p.ci_low)),
      high: s.periods.map((p) => scaled(p.ci_high)),
    },
    color: s.labelId === null ? undefined : getSpeciesColor(s.labelId),
  });

  const chart = (shown: NamedTrendSeries[], ref?: DrawnChartRef) => (
    <TrendLineChart
      chartRef={ref}
      labels={periods.map((p) => p.period)}
      spans={periods}
      lines={shown.map(lineOf)}
      yTitle={t("trend.chart.axis", "Observations {{unit}}", { unit: rateLabel() })}
      tooltip={(_series, index, _value, line) =>
        tooltipLines(shown[line].periods[index], shown[line].name)
      }
    />
  );

  return (
    <div className="rounded-lg border bg-card p-4">
      {isLoading ? (
        <Message>{t("common.loading", "Loading...")}</Message>
      ) : periods.length === 0 ? (
        <Message>{t("trend.empty.noEffort", "No site with camera effort in this selection")}</Message>
      ) : periods.length === 1 ? (
        <Message>
          {periodSize === "week"
            ? t("trend.empty.singleWeek", "This date range is a single week, too short to draw a trend. Species rates covers it.")
            : t("trend.empty.singleMonth", "This date range is a single month, too short to draw a trend. Species rates covers it.")}
        </Message>
      ) : !hasMean ? (
        <Message>
          {periodSize === "week"
            ? t("trend.empty.partWeek", "No site was active for 80% of any week in this selection. Species rates still counts every site.")
            : t("trend.empty.partMonth", "No site was active for 80% of any month in this selection. Species rates still counts every site.")}
        </Message>
      ) : separate && series.length > 1 ? (
        <div className="grid grid-cols-1 gap-x-6 gap-y-4 lg:grid-cols-2">
          {series.map((s) => (
            <div key={s.labelId}>
              <h3 className="mb-3 font-semibold">{s.name}</h3>
              <div className="h-64">{chart([s])}</div>
            </div>
          ))}
        </div>
      ) : (
        <div className="h-[28rem]">{chart(series, chartRef)}</div>
      )}
    </div>
  );
}
