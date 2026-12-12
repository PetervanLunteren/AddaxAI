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

import type { FilterChip } from "../../lib/filter-chips";
import { useQuery } from "@tanstack/react-query";
import {
  Circle,
  Group,
  Hexagon,
} from "lucide-react";

import { sequencesApi } from "../../api/sequences";
import { sitesApi } from "../../api/sites";
import { ControlBar, ControlField } from "../ui/control-bar";
import { DateRangePicker } from "../ui/date-range-picker";
import { MultiSelect, type MultiSelectOption } from "../ui/multi-select";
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

  const { data: sites } = useQuery({
    queryKey: ["sites", projectId],
    queryFn: () => sitesApi.list(projectId),
    enabled: !!projectId,
  });

  const { data: filterOptions } = useQuery({
    queryKey: ["sequence-filter-options", projectId],
    queryFn: () => sequencesApi.getFilterOptions(projectId),
    enabled: !!projectId,
  });


  const siteOptions: MultiSelectOption[] =
    sites?.map((s) => ({ value: s.id, label: s.name })) ?? [];


  return (
    <ControlBar chips={chips} onClearAll={onClearAll}>
      <ControlField label="View mode">
        <SegmentedControl
          options={[
            { value: "hexbins", title: "Hexbins", icon: <Hexagon className="h-4 w-4" /> },
            { value: "points", title: "Points", icon: <Circle className="h-4 w-4" /> },
            { value: "clusters", title: "Clusters", icon: <Group className="h-4 w-4" /> },
          ]}
          value={viewMode}
          onChange={(v) => onViewModeChange(v as ViewMode)}
        />
      </ControlField>

      <ControlField label="Sites">
        <MultiSelect
          options={siteOptions}
          value={filters.site_ids ?? []}
          onChange={(v) =>
            onChange({ ...filters, site_ids: v.length ? v : undefined })
          }
          placeholder="All sites"
          searchPlaceholder="Search sites..."
          emptyMessage="No sites found."
          summary={(n) => `${n} site${n > 1 ? "s" : ""}`}
        />
      </ControlField>

      <ControlField label="Date range">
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

      <ControlField label="Labels">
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
      <ControlField label="Colours">
        <Select value={ramp} onValueChange={(v) => onRampChange(v as RateRamp)}>
          <SelectTrigger className="h-9 min-h-9">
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
