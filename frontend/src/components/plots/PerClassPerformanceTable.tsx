/**
 * Per-class performance table.
 *
 * Precision / recall / F1 / support per class, plus macro and weighted
 * averages, computed server-side from the same data as the confusion
 * matrix. The F1 column uses the diverging status palette; the other
 * metric columns stay plain.
 */

import { t } from "i18next";
import { Info, Loader2 } from "lucide-react";
import { formatNumber, formatPercent } from "../../lib/numbers";
import { formatLocale } from "../../lib/locale";

import { f1DivergingColor } from "../../lib/metric-colors";
import { resolveSpeciesName } from "../../lib/species-name-mode";
import type { PerformanceResponse } from "../../api/performance";
import { performanceClassName } from "./performance-class-name";

interface PerClassPerformanceTableProps {
  data: PerformanceResponse | undefined;
  loading: boolean;
}

const PCT = new Intl.NumberFormat(formatLocale(), {
  style: "percent",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

function fmt(value: number | null): string {
  if (value === null) return "–";
  const s = PCT.format(value);
  // 100% always renders without trailing ".0" for visual cleanliness.
  return s === PCT.format(1) ? formatPercent(1) : s;
}

// Rows that are not classifier predictions in the normal sense.
// Styled muted + italic so they read as context, not as species rows,
// and flagged so their tooltips can explain the distinction.
// Which classes are the detector's comes with the response: it depends on
// the detector ("fish" for one, "animal" for another).
// eslint-disable-next-line no-restricted-syntax -- the backend's ids of these classes
const SEMANTIC_BUCKETS = new Set(["Higher-level taxa", "No taxonomy"]);

function nonClassifierRow(className: string, detectorClasses: string[]): boolean {
  return (
    className === "other"
    || detectorClasses.includes(className)
    || SEMANTIC_BUCKETS.has(className)
  );
}

export function PerClassPerformanceTable({
  data,
  loading,
}: PerClassPerformanceTableProps) {
  if (loading && !data) {
    return (
      <div className="flex items-center justify-center rounded-lg border bg-card p-16">
        <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
        <span className="ml-2 text-sm text-muted-foreground">
          {t("performance.table.loading", "Computing metrics...")}
        </span>
      </div>
    );
  }

  if (!data) return null;

  if (data.classes.length === 0 || data.grand_total === 0) {
    return (
      <div className="rounded-lg border bg-card p-8 text-center space-y-2">
        <div className="text-sm font-medium text-foreground">
          {t("performance.table.empty", "Nothing to score yet")}
        </div>
        <div className="text-sm text-muted-foreground max-w-xl mx-auto">
          {t("performance.table.emptyHelp", "Precision, recall, and F1 require verified detections. Verify some detections on the Labels page to populate this table.")}
        </div>
      </div>
    );
  }

  return (
    <div className="rounded-lg border bg-card">
      <div className="overflow-x-auto p-4">
        <div className="inline-block overflow-hidden rounded-md border bg-background">
          <table className="text-sm">
          <thead className="border-b">
            <tr className="text-xs text-muted-foreground">
              <th className="text-left py-2 pl-4 pr-6 font-medium">{t("performance.table.class", "Class")}</th>
              <th className="text-right py-2 px-6 font-medium">{t("performance.table.support", "Support")}</th>
              <th className="text-right py-2 px-6 font-medium">{t("performance.table.precision", "Precision")}</th>
              <th className="text-right py-2 px-6 font-medium">{t("performance.table.recall", "Recall")}</th>
              <th className="text-right py-2 pl-6 pr-4 font-medium">{t("performance.table.f1", "F1")}</th>
            </tr>
          </thead>
          <tbody>
            {data.per_class.filter((m) => m.support > 0).map((m) => {
              const f1Style = f1DivergingColor(m.f1);
              const isOther = m.class_name === "other";
              const isNonAI = nonClassifierRow(m.class_name, data.detector_classes);
              const rowTitle = isNonAI
                ? t("performance.table.notAveraged", "Not averaged into the macro / weighted rows below")
                : undefined;
              return (
                <tr
                  key={m.class_name}
                  title={rowTitle}
                  className={`border-b ${
                    isNonAI ? "italic text-muted-foreground" : ""
                  }`}
                  style={{
                    borderStyle: isOther ? "dashed" : undefined,
                  }}
                >
                  <td className="py-1.5 pl-4 pr-6 truncate max-w-[280px]">
                    {performanceClassName(m.class_name, resolveSpeciesName(m), data.detector_classes)}
                  </td>
                  <td className="py-1.5 px-6 text-right tabular-nums">
                    {formatNumber(m.support)}
                  </td>
                  <td className="py-1.5 px-6 text-right tabular-nums">
                    {fmt(m.precision)}
                  </td>
                  <td className="py-1.5 px-6 text-right tabular-nums">
                    {fmt(m.recall)}
                  </td>
                  <td
                    className="py-1.5 pl-6 pr-4 text-right tabular-nums"
                    style={{
                      background: f1Style.background,
                      color: f1Style.color,
                    }}
                  >
                    {fmt(m.f1)}
                  </td>
                </tr>
              );
            })}
          </tbody>
          <tfoot className="border-t-2">
            <SummaryRow
              label={t("performance.table.macro", "Macro avg")}
              precision={data.macro_precision}
              recall={data.macro_recall}
              f1={data.macro_f1}
            />
            <SummaryRow
              label={t("performance.table.weighted", "Weighted avg")}
              precision={data.weighted_precision}
              recall={data.weighted_recall}
              f1={data.weighted_f1}
            />
          </tfoot>
        </table>
        </div>
      </div>

      <ReportFooter data={data} />
    </div>
  );
}

function ReportFooter({ data }: { data: PerformanceResponse }) {
  const totalInScope =
    data.grand_total + data.skipped_unverified + data.skipped_no_prediction;
  if (totalInScope === 0) return null;
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 border-t px-4 py-3 text-xs text-muted-foreground">
      <Info className="h-3.5 w-3.5" />
      <span>
        {t("performance.footer.basedOn", {
          count: data.grand_total,
          number: formatNumber(data.grand_total),
          total: formatNumber(totalInScope),
          defaultValue_one:
            "Based on {{number}} verified detection of {{total}} in the filtered range",
          defaultValue_other:
            "Based on {{number}} verified detections of {{total}} in the filtered range",
        })}
      </span>
      {data.skipped_unverified > 0 && (
        <>
          <span aria-hidden="true">·</span>
          <span>
            {t("performance.footer.unverified", {
              count: data.skipped_unverified,
              number: formatNumber(data.skipped_unverified),
              defaultValue_one: "{{number}} not yet verified",
              defaultValue_other: "{{number}} not yet verified",
            })}
          </span>
        </>
      )}
      {data.skipped_no_prediction > 0 && (
        <>
          <span aria-hidden="true">·</span>
          <span>
            {t("performance.footer.excluded", {
              count: data.skipped_no_prediction,
              number: formatNumber(data.skipped_no_prediction),
              defaultValue_one:
                "{{number}} excluded (no stored prediction; re-run analysis to include them)",
              defaultValue_other:
                "{{number}} excluded (no stored prediction; re-run analysis to include them)",
            })}
          </span>
        </>
      )}
    </div>
  );
}

interface SummaryRowProps {
  label: string;
  precision: number | null;
  recall: number | null;
  f1: number | null;
}

function SummaryRow({ label, precision, recall, f1 }: SummaryRowProps) {
  const f1Style = f1DivergingColor(f1);
  return (
    <tr>
      <td className="py-1.5 pl-4 pr-6 font-medium whitespace-nowrap">{label}</td>
      <td />
      <td className="py-1.5 px-6 text-right tabular-nums font-medium">
        {fmt(precision)}
      </td>
      <td className="py-1.5 px-6 text-right tabular-nums font-medium">
        {fmt(recall)}
      </td>
      <td
        className="py-1.5 pl-6 pr-4 text-right tabular-nums font-medium"
        style={{ background: f1Style.background, color: f1Style.color }}
      >
        {fmt(f1)}
      </td>
    </tr>
  );
}
