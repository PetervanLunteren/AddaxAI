/**
 * Filter bar for the Map page.
 *
 * Five cells, the most a control bar holds:
 *   view mode | sites | date range | labels | colours
 *
 * All state is controlled via props; the parent page owns the filter
 * values and persists them (URL for data filters, localStorage for the
 * two display choices). The background is chosen inside the map itself.
 */

import { t } from "i18next";
import type { FilterChip } from "../../lib/filter-chips";
import { useQuery } from "@tanstack/react-query";
import {
  Circle,
  Group,
  Hexagon,
} from "lucide-react";

import { sequencesApi } from "../../api/sequences";
import { SitesField } from "../sites/SitesField";
import { ControlBar, ControlField } from "../ui/control-bar";
import { DateRangePicker } from "../ui/date-range-picker";
import { SegmentedControl } from "../ui/segmented-control";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "../ui/select";
import { RATE_RAMPS, type RateRamp } from "../../lib/heat-color-scale";
import { LabelFilterField } from "../verify/LabelFilterField";

export type ViewMode = "hexbins" | "points" | "clusters";

export interface MapFilters {
  site_ids?: string[];
  date_from?: string;
  date_to?: string;
  labels?: string[];
}

interface MapFilterBarProps {
  /** Active-filter chips, rendered inside the card by the shell. */
  chips: FilterChip[];
  onClearAll: () => void;
  projectId: string;
  filters: MapFilters;
  onChange: (next: MapFilters) => void;
  viewMode: ViewMode;
  onViewModeChange: (mode: ViewMode) => void;
  ramp: RateRamp;
  onRampChange: (ramp: RateRamp) => void;
}

export function MapFilterBar({
  chips,
  onClearAll,
  projectId,
  filters,
  onChange,
  viewMode,
  onViewModeChange,
  ramp,
  onRampChange,
}: MapFilterBarProps) {


  const { data: filterOptions } = useQuery({
    queryKey: ["sequence-filter-options", projectId],
    queryFn: () => sequencesApi.getFilterOptions(projectId),
    enabled: !!projectId,
  });


  return (
    <ControlBar chips={chips} onClearAll={onClearAll}>
      <ControlField label={t("map.filter.viewMode", "View mode")}>
        <SegmentedControl
          options={[
            { value: "hexbins", title: t("map.filter.hexbins", "Hexbins"), icon: <Hexagon className="h-4 w-4" /> },
            { value: "points", title: t("map.filter.points", "Points"), icon: <Circle className="h-4 w-4" /> },
            { value: "clusters", title: t("map.filter.clusters", "Clusters"), icon: <Group className="h-4 w-4" /> },
          ]}
          value={viewMode}
          onChange={(v) => onViewModeChange(v as ViewMode)}
        />
      </ControlField>

      <SitesField
        projectId={projectId}
        value={filters.site_ids ?? []}
        onChange={(v) => onChange({ ...filters, site_ids: v.length ? v : undefined })}
        includeNoSite={false}
      />

      <ControlField label={t("common.dateRange", "Date range")}>
        <DateRangePicker
          from={filters.date_from}
          to={filters.date_to}
          onChange={({ from, to }) =>
            onChange({ ...filters, date_from: from, date_to: to })
          }
          minDate={filterOptions?.date_range?.min}
          maxDate={filterOptions?.date_range?.max}
        />
      </ControlField>

      <ControlField label={t("common.labels", "Labels")}>
        <LabelFilterField
          projectId={projectId}
          value={filters.labels}
          onChange={(labels) => onChange({ ...filters, labels })}
          scope={{
            siteIds: filters.site_ids,
            dateFrom: filters.date_from,
            dateTo: filters.date_to,
          }}
        />
      </ControlField>

      {/* Colours: the ramp the rates are drawn in. A choice, because
          no one ramp reads on every background. */}
      <ControlField label={t("map.filter.colours", "Colours")}>
        <Select value={ramp} onValueChange={(v) => onRampChange(v as RateRamp)}>
          <SelectTrigger size="bar">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {RATE_RAMPS.map((r) => (
              <SelectItem key={r.id} value={r.id}>
                {r.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </ControlField>
    </ControlBar>
  );
}
