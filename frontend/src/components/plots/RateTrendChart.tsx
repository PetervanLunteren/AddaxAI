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

import type { TrendPeriod, TrendPeriodSize } from "../../api/statistics";
import { formatRate, rateFromPer100, rateLabel } from "../../lib/trap-night-rate";
import type { DrawnChartRef } from "../../lib/chart-image";
import { useChartColors } from "../../lib/theme";
import { TrendLineChart, type TrendLine } from "./TrendLineChart";

/** A line of the chart with the name it is shown under. */
export interface NamedTrendSeries {
  /** The species, or null for the summed line. */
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
  const sites = `${period.n_sites} site${period.n_sites === 1 ? "" : "s"}`;
  if (period.mean === null) return [];
  const lines = [`${name ?? "Mean"}: ${formatRate(rateFromPer100(period.mean))} ${rateLabel()}`];
  if (period.ci_low !== null && period.ci_high !== null) {
    lines.push(
      `95% CI: ${formatRate(rateFromPer100(period.ci_low))} to ${formatRate(rateFromPer100(period.ci_high))}`,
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
  const colors = useChartColors();
  // Effort is the same for every line, so one line answers for all.
  const periods = series[0]?.periods ?? [];
  const hasMean = periods.some((p) => p.mean !== null);

  // A species keeps the colour of its place in the selection, also in a
  // chart of its own. The summed line is teal ink, as one line always is.
  const lineOf = (s: NamedTrendSeries, index: number): TrendLine => ({
    label: s.name ?? "Mean rate",
    values: s.periods.map((p) => scaled(p.mean)),
    band: {
      label: "95% confidence interval",
      low: s.periods.map((p) => scaled(p.ci_low)),
      high: s.periods.map((p) => scaled(p.ci_high)),
    },
    color: s.name === null ? undefined : colors.categories[index % colors.categories.length],
  });

  const chart = (shown: NamedTrendSeries[], firstIndex: number, ref?: DrawnChartRef) => (
    <TrendLineChart
      chartRef={ref}
      labels={periods.map((p) => p.period)}
      spans={periods}
      lines={shown.map((s, i) => lineOf(s, firstIndex + i))}
      yTitle={`Observations ${rateLabel()}`}
      tooltip={(_series, index, _value, line) =>
        tooltipLines(shown[line].periods[index], shown[line].name)
      }
    />
  );

  return (
    <div className="rounded-lg border bg-card p-4">
      {isLoading ? (
        <Message>Loading...</Message>
      ) : periods.length === 0 ? (
        <Message>No site with camera effort in this selection</Message>
      ) : periods.length === 1 ? (
        <Message>
          This date range is a single {periodSize}, too short to draw a
          trend. Species rates covers it.
        </Message>
      ) : !hasMean ? (
        <Message>
          No site was active for 80% of any {periodSize} in this
          selection. Species rates still counts every site.
        </Message>
      ) : separate && series.length > 1 ? (
        <div className="grid grid-cols-1 gap-x-6 gap-y-4 lg:grid-cols-2">
          {series.map((s, i) => (
            <div key={s.name}>
              <h3 className="mb-3 font-semibold">{s.name}</h3>
              <div className="h-64">{chart([s], i)}</div>
            </div>
          ))}
        </div>
      ) : (
        <div className="h-[28rem]">{chart(series, 0, chartRef)}</div>
      )}
    </div>
  );
}
