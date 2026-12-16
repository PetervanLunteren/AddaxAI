/**
 * Control bar for the Insights → Deployment timeline page. Five cells:
 *   Sites | Date range | Sort | View | Density
 */

import { t } from "i18next";
import type { FilterChip } from "../../lib/filter-chips";
import { ChartGantt, Grid3x3, Rows2, Rows4 } from "lucide-react";

import { SitesField } from "../sites/SitesField";
import { ControlBar, ControlField } from "../ui/control-bar";
import { DateRangePicker } from "../ui/date-range-picker";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "../ui/select";
import { SegmentedControl } from "../ui/segmented-control";

export type TimelineSort =
  | "alpha"
  | "chrono"
  | "trap-nights"
  | "deployments"
  | "recent";

export const TIMELINE_SORT_OPTIONS: { value: TimelineSort; label: string }[] = [
  { value: "alpha", label: t("timeline.sort.alpha", "Site name (alphabetically)") },
  { value: "chrono", label: t("timeline.sort.chrono", "First deployment (earliest)") },
  { value: "trap-nights", label: t("timeline.sort.trapNights", "Trap-nights (most first)") },
  { value: "deployments", label: t("timeline.sort.deployments", "Deployments (most first)") },
  { value: "recent", label: t("timeline.sort.recent", "Most recent activity") },
];

export type TimelineDensity = "normal" | "compact";

/** Bars show when a site was monitored, the heatmap how much it captured. */
export type TimelineViewMode = "bars" | "heatmap";

export interface TimelinePageFilters {
  siteIds: string[];
  dateFrom: string | null;
  dateTo: string | null;
  sort: TimelineSort;
  density: TimelineDensity;
  viewMode: TimelineViewMode;
}

interface DeploymentTimelineFilterBarProps {
  /** Active-filter chips, rendered inside the card by the shell. */
  chips: FilterChip[];
  onClearAll: () => void;
  projectId: string;
  filters: TimelinePageFilters;
  onChange: (next: TimelinePageFilters) => void;
}

export function DeploymentTimelineFilterBar({
  chips,
  onClearAll,
  projectId,
  filters,
  onChange,
}: DeploymentTimelineFilterBarProps) {

  const update = (patch: Partial<TimelinePageFilters>) =>
    onChange({ ...filters, ...patch });

  return (
    <ControlBar chips={chips} onClearAll={onClearAll}>
      <SitesField
        projectId={projectId}
        value={filters.siteIds}
        onChange={(siteIds) => update({ siteIds })}
      />

      <ControlField label={t("common.dateRange", "Date range")}>
        <DateRangePicker
          from={filters.dateFrom}
          to={filters.dateTo}
          onChange={({ from, to }) =>
            update({ dateFrom: from ?? null, dateTo: to ?? null })
          }
        />
      </ControlField>

      <ControlField label={t("timeline.filter.sort", "Sort")}>
        <Select
          value={filters.sort}
          onValueChange={(v) => update({ sort: v as TimelineSort })}
        >
          <SelectTrigger size="bar">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {TIMELINE_SORT_OPTIONS.map((opt) => (
              <SelectItem key={opt.value} value={opt.value}>
                {opt.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </ControlField>

      <ControlField label={t("timeline.filter.view", "View")}>
        <SegmentedControl
          options={[
            {
              value: "bars",
              title: t("timeline.filter.bars", "Bars: when each site was monitored"),
              icon: <ChartGantt className="h-4 w-4" />,
            },
            {
              value: "heatmap",
              title: t("timeline.filter.heatmap", "Heatmap: how many files arrived each day"),
              icon: <Grid3x3 className="h-4 w-4" />,
            },
          ]}
          value={filters.viewMode}
          onChange={(v) => update({ viewMode: v as TimelineViewMode })}
        />
      </ControlField>

      <ControlField label={t("timeline.filter.density", "Density")}>
        <SegmentedControl
          options={[
            {
              value: "normal",
              title: t("timeline.filter.normal", "Normal: site names visible"),
              icon: <Rows2 className="h-4 w-4" />,
            },
            {
              value: "compact",
              title: t("timeline.filter.compact", "Compact: thin lines, no site labels"),
              icon: <Rows4 className="h-4 w-4" />,
            },
          ]}
          value={filters.density}
          onChange={(v) => update({ density: v as TimelineDensity })}
        />
      </ControlField>
    </ControlBar>
  );
}
