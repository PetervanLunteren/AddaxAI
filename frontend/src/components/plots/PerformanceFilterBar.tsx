/**
 * Control bar shared by the confusion matrix and classification report.
 *
 * Controlled: the parent page owns the filter values and persists them
 * to the URL. The Display toggle is matrix-specific (the report is
 * always a ratio view); it's rendered only when `showModeToggle` is on.
 */

import { t } from "i18next";
import type { FilterChip } from "../../lib/filter-chips";

import type { TaxonomicRank } from "../../lib/taxonomic-rank";
import { SitesField } from "../sites/SitesField";
import { ControlBar, ControlField } from "../ui/control-bar";
import { SegmentedControl } from "../ui/segmented-control";
import { TaxonomicRankPicker } from "../ui/taxonomic-rank-picker";

export type TopN = "10" | "20" | "all";
export type MatrixMode = "counts" | "recall" | "precision";

export interface PerformancePageFilters {
  siteIds: string[];
  taxonomicRank: TaxonomicRank;
  topN: TopN;
  mode: MatrixMode;
}

interface PerformanceFilterBarProps {
  /** Active-filter chips, rendered inside the card by the shell. */
  chips: FilterChip[];
  onClearAll: () => void;
  projectId: string;
  filters: PerformancePageFilters;
  onChange: (next: PerformancePageFilters) => void;
  /** When true, render the matrix display-mode toggle. Matrix only. */
  showModeToggle?: boolean;
}

function textIcon(text: string) {
  return <span className="text-xs font-medium px-1">{text}</span>;
}

const TOP_N_OPTIONS = [
  { value: "10", title: t("performance.show.top10Title", "Top 10 classes"), icon: textIcon(t("performance.show.top10", "top 10")) },
  { value: "20", title: t("performance.show.top20Title", "Top 20 classes"), icon: textIcon(t("performance.show.top20", "top 20")) },
  { value: "all", title: t("performance.show.allTitle", "All classes"), icon: textIcon(t("performance.show.all", "all")) },
];

const MODE_OPTIONS = [
  {
    value: "counts",
    title: t("performance.mode.countsTitle", "Absolute counts"),
    icon: textIcon(t("performance.mode.counts", "counts")),
  },
  {
    value: "recall",
    title: t("performance.mode.recallTitle", "Recall: row-normalised (diagonal = per-class recall)"),
    icon: textIcon(t("performance.mode.recall", "recall")),
  },
  {
    value: "precision",
    title: t("performance.mode.precisionTitle", "Precision: column-normalised (diagonal = per-class precision)"),
    icon: textIcon(t("performance.mode.precision", "precision")),
  },
];

export function PerformanceFilterBar({
  chips,
  onClearAll,
  projectId,
  filters,
  onChange,
  showModeToggle = false,
}: PerformanceFilterBarProps) {

  const update = (patch: Partial<PerformancePageFilters>) =>
    onChange({ ...filters, ...patch });

  return (
    <ControlBar chips={chips} onClearAll={onClearAll}>
      <ControlField label={t("performance.filter.rank", "Taxonomic rank")}>
        <TaxonomicRankPicker
          value={filters.taxonomicRank}
          onChange={(v) => update({ taxonomicRank: v })}
        />
      </ControlField>

      {showModeToggle && (
        <ControlField label={t("performance.filter.display", "Display")}>
          <SegmentedControl
            options={MODE_OPTIONS}
            value={filters.mode}
            onChange={(v) => update({ mode: v as MatrixMode })}
          />
        </ControlField>
      )}

      <ControlField label={t("performance.filter.show", "Show")}>
        <SegmentedControl
          options={TOP_N_OPTIONS}
          value={filters.topN}
          onChange={(v) => update({ topN: v as TopN })}
        />
      </ControlField>

      <SitesField
        projectId={projectId}
        value={filters.siteIds}
        onChange={(siteIds) => update({ siteIds })}
      />
    </ControlBar>
  );
}
