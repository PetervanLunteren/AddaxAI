/**
 * One label's calibration curve: the chance the AI label is right per
 * score, with its 95% band. Drawn only over the answered score range;
 * the backend never extrapolates and neither does this.
 */

import { t } from "i18next";
import { useMemo } from "react";
import { formatLocale } from "../../lib/locale";
import { formatDecimals, formatPercent } from "../../lib/numbers";
import { Line } from "react-chartjs-2";
import {
  Chart as ChartJS,
  Filler,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
  type ChartData,
  type ChartOptions,
} from "chart.js";

import type { CalibrationLabel } from "../../api/calibration";
import { useChartColors } from "../../lib/theme";

ChartJS.register(LinearScale, PointElement, LineElement, Tooltip, Filler);

export function CalibrationCurve({ row }: { row: CalibrationLabel }) {
  const colors = useChartColors();
  const curve = useMemo(() => row.curve ?? [], [row.curve]);

  const data: ChartData<"line"> = useMemo(
    () => ({
      // Nothing shows these labels, they tell the datasets apart.
      datasets: [
        {
          label: "upper",
          data: curve.map((pt) => ({ x: pt.score, y: pt.upper })),
          borderColor: "transparent",
          pointRadius: 0,
        },
        {
          // Filled down to the dataset above, so the band sits between them.
          label: "lower",
          data: curve.map((pt) => ({ x: pt.score, y: pt.lower })),
          borderColor: "transparent",
          backgroundColor: colors.withAlpha(colors.primaryInk, 0.15),
          fill: "-1",
          pointRadius: 0,
        },
        {
          label: "curve",
          data: curve.map((pt) => ({ x: pt.score, y: pt.p })),
          borderColor: colors.primaryInk,
          borderWidth: 2,
          pointRadius: 0,
        },
      ],
    }),
    [curve, colors],
  );

  const options: ChartOptions<"line"> = useMemo(
    () => ({
      locale: formatLocale(),
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          mode: "index",
          intersect: false,
          filter: (item) => item.dataset.label === "curve",
          callbacks: {
            title: (items) =>
              t("calibration.curve.score", "Score {{score}}", {
                score: formatDecimals(Number(items[0].parsed.x), 3),
              }),
            label: (item) => {
              const pt = curve[item.dataIndex];
              return t("calibration.curve.right", "{{percent}} right (95% band {{low}} to {{high}})", {
                percent: formatPercent(pt.p),
                low: formatPercent(pt.lower),
                high: formatPercent(pt.upper),
              });
            },
          },
        },
      },
      scales: {
        x: {
          type: "linear",
          // The curve covers the answered scores only, so the axis does too;
          // auto-scaling padded it down to the next round tick.
          min: curve[0]?.score,
          max: curve[curve.length - 1]?.score,
          title: { display: true, text: t("calibration.curve.xAxis", "AI score"), color: colors.axis },
          ticks: { color: colors.axis },
          grid: { color: colors.grid },
        },
        y: {
          min: 0,
          max: 1,
          title: { display: true, text: t("calibration.curve.yAxis", "Labels right"), color: colors.axis },
          ticks: { color: colors.axis, callback: (v) => formatPercent(Number(v)) },
          grid: { color: colors.grid },
        },
      },
    }),
    [curve, colors],
  );

  return (
    <div className="h-56">
      <Line data={data} options={options} />
    </div>
  );
}
