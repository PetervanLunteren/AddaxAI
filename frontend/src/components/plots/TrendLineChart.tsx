/**
 * The line chart both trend cards draw: a rate per period over time.
 *
 * Presentational: it gets ready values and knows nothing about where
 * they come from. The Explore card gives it one line with a dashed
 * moving average; the Trend page gives it the mean of the site rates
 * with a shaded 95% confidence band, as one line or one per species.
 * One component, so the two cannot drift apart in colour, axis styling
 * or tooltip behaviour.
 *
 * A null value is a gap in the line: a period without effort, or one no
 * site ran long enough to count in. It is never drawn as zero.
 */

import { t } from "i18next";
import { useCallback, useMemo } from "react";
import { formatNumber } from "../../lib/numbers";
import { Line } from "react-chartjs-2";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Tooltip,
  Legend,
  Filler,
  type ChartDataset,
  type ChartOptions,
} from "chart.js";

import { formatCameraDate } from "../../lib/datetime";
import type { DrawnChartRef } from "../../lib/chart-image";
import { useChartColors } from "../../lib/theme";

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Tooltip, Legend, Filler);

type Values = (number | null)[];

/** Which drawn line a tooltip row is for. The band has no rows. */
export type TrendSeries = "line" | "dashed";

/** One solid line. */
export interface TrendLine {
  label: string;
  values: Values;
  /** A shaded band around the line, e.g. a confidence interval. */
  band?: { label: string; low: Values; high: Values };
  /** Left out, the line is teal ink: with one line the colour carries no
   *  information. */
  color?: string;
}

/** The days a period covers, for the tooltip title: "15 Jan 2024" for
 *  a day, "15 Jan 2024 to 21 Jan 2024" for a longer period. */
export interface PeriodSpan {
  start: string;
  end: string;
}

function spanTitle({ start, end }: PeriodSpan): string {
  const first = formatCameraDate(start);
  return start === end
    ? first
    : t("common.fromTo", "{{from}} to {{to}}", { from: first, to: formatCameraDate(end) });
}

interface TrendLineChartProps {
  /** One label per period, on the x axis. */
  labels: string[];
  /** The days of each period, so the tooltip says which dates a point
   *  covers instead of a week number. */
  spans: PeriodSpan[];
  /** The solid lines. A single line without a band gets the area under
   *  it filled. */
  lines: TrendLine[];
  /** A dashed second line, e.g. a moving average. */
  dashed?: { label: string; values: Values };
  yTitle: string;
  /** Tooltip text for a point; an array is one row per entry. `line` is
   *  the position of the solid line in `lines`. */
  tooltip: (series: TrendSeries, index: number, value: number, line: number) => string | string[];
  /** The drawn chart, for a page that saves it as an image. */
  chartRef?: DrawnChartRef;
}

export function TrendLineChart({
  labels,
  spans,
  lines,
  dashed,
  yTitle,
  tooltip,
  chartRef,
}: TrendLineChartProps) {
  // Teal ink from the theme (lighter in dark, where raw brand teal
  // disappears into the card) unless a line brings its own colour.
  const colors = useChartColors();
  const lineColor = colors.primaryInk;

  const createGradient = useCallback(
    (ctx: CanvasRenderingContext2D, chartArea: { top: number; bottom: number }) => {
      const gradient = ctx.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
      gradient.addColorStop(0, colors.withAlpha(lineColor, 0.4));
      gradient.addColorStop(1, colors.withAlpha(lineColor, 0.02));
      return gradient;
    },
    [colors, lineColor],
  );

  // Each dataset says which series it is and which line it belongs to,
  // so the tooltip can ask the caller for its text and skip the band's
  // two edges.
  const { datasets, seriesOf, lineOf } = useMemo(() => {
    const out: ChartDataset<"line", Values>[] = [];
    const roles: (TrendSeries | "band-low" | "band-high")[] = [];
    const owners: number[] = [];
    const fillUnder = lines.length === 1 && !lines[0].band;
    lines.forEach((line, index) => {
      const color = line.color ?? lineColor;
      if (line.band) {
        // The lower edge is invisible; the upper edge fills down to it.
        const edge = {
          label: line.band.label,
          borderWidth: 0,
          pointRadius: 0,
          pointHoverRadius: 0,
          tension: 0.3,
        };
        out.push(
          { ...edge, data: line.band.low, fill: false },
          {
            ...edge,
            data: line.band.high,
            backgroundColor: colors.withAlpha(color, 0.18),
            fill: "-1",
          },
        );
        roles.push("band-low", "band-high");
        owners.push(index, index);
      }
      out.push({
        label: line.label,
        data: line.values,
        borderColor: color,
        backgroundColor: fillUnder
          ? (context: { chart: ChartJS }) => {
              const { chart } = context;
              if (!chart.chartArea) return colors.withAlpha(color, 0.2);
              return createGradient(chart.ctx, chart.chartArea);
            }
          : lines.length > 1
            ? color
            : "transparent",
        fill: fillUnder,
        tension: 0.3,
        pointRadius: line.values.length > 60 ? 0 : 3,
        pointHoverRadius: 5,
      });
      roles.push("line");
      owners.push(index);
    });
    if (dashed) {
      out.push({
        label: dashed.label,
        data: dashed.values,
        borderColor: lineColor,
        backgroundColor: "transparent",
        borderDash: [6, 4],
        fill: false,
        tension: 0.3,
        pointRadius: 0,
        pointHoverRadius: 0,
      });
      roles.push("dashed");
      owners.push(0);
    }
    return { datasets: out, seriesOf: roles, lineOf: owners };
  }, [lines, dashed, colors, lineColor, createGradient]);

  const isDrawnLine = (datasetIndex: number) =>
    seriesOf[datasetIndex] === "line" || seriesOf[datasetIndex] === "dashed";

  const options: ChartOptions<"line"> = {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: {
        display: true,
        position: "top",
        align: "end",
        labels: {
          boxWidth: 24,
          usePointStyle: false,
          color: colors.axis,
          // A band is two datasets with one name: one line shows the
          // filled one, several lines show only themselves.
          filter: (item) => {
            const role = seriesOf[item.datasetIndex ?? 0];
            return role === "band-high" ? lines.length === 1 : role !== "band-low";
          },
        },
      },
      tooltip: {
        // No rows for the band's edges, a gap, or a moving average that
        // is still warming up.
        filter: (item) => isDrawnLine(item.datasetIndex) && item.parsed.y != null,
        callbacks: {
          title: (items) => (items.length ? spanTitle(spans[items[0].dataIndex]) : ""),
          label: (context) => {
            const series = seriesOf[context.datasetIndex];
            const y = context.parsed.y;
            if ((series !== "line" && series !== "dashed") || y == null) return "";
            return tooltip(series, context.dataIndex, y, lineOf[context.datasetIndex]);
          },
        },
      },
    },
    scales: {
      x: {
        ticks: {
          maxTicksLimit: 12,
          maxRotation: 45,
          color: colors.axis,
        },
        grid: { display: false },
      },
      y: {
        beginAtZero: true,
        title: { display: true, text: yTitle, color: colors.axis },
        ticks: {
          callback: (value) => formatNumber(Number(value)),
          color: colors.axis,
        },
        grid: { color: colors.grid },
      },
    },
  };

  return <Line ref={chartRef} data={{ labels, datasets }} options={options} />;
}
