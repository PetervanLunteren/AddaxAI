/**
 * Control bar for the Insights → Activity overlap page. Five cells:
 *   Label A | Label B | Sites | Date range | Time axis
 *
 * All state is controlled via props; the parent page owns the filter
 * values and persists them (URL for data filters, URL for the axis
 * and bands-visible flags).
 */

import { useMemo } from "react";
import type { FilterChip } from "../../lib/filter-chips";
import { useQuery } from "@tanstack/react-query";
import { Clock, Sun } from "lucide-react";

import { sitesApi } from "../../api/sites";
import { useNoSiteDeployments } from "../../hooks/useNoSiteDeployments";
import { buildSiteOptions } from "../../lib/site-filter-options";
import { ControlBar, ControlField } from "../ui/control-bar";
import { DateRangePicker } from "../ui/date-range-picker";
import { MultiSelect, type MultiSelectOption } from "../ui/multi-select";
import { SegmentedControl } from "../ui/segmented-control";
import { SpeciesPicker } from "./SpeciesPicker";
import { useSpeciesSlotColors } from "./ActivityOverlapChart";

export type TimeAxis = "clock" | "sun";

export interface ActivityOverlapPageFilters {
  speciesA: string | null;
  speciesB: string | null;
  siteIds: string[];
  dateFrom: string | null;
  dateTo: string | null;
  timeAxis: TimeAxis;
}

interface ActivityOverlapFilterBarProps {
  /** Active-filter chips, rendered inside the card by the shell. */
  chips: FilterChip[];
  onClearAll: () => void;
  projectId: string;
  filters: ActivityOverlapPageFilters;
  onChange: (next: ActivityOverlapPageFilters) => void;
}

export function ActivityOverlapFilterBar({
  chips,
  onClearAll,
  projectId,
  filters,
  onChange,
}: ActivityOverlapFilterBarProps) {
  const slotColors = useSpeciesSlotColors();
  const { data: sites } = useQuery({
    queryKey: ["sites", projectId],
    queryFn: () => sitesApi.list(projectId),
    enabled: !!projectId,
  });
  const { data: noSite } = useNoSiteDeployments(projectId);

  const siteOptions: MultiSelectOption[] = useMemo(
    () => buildSiteOptions(sites, noSite?.count ?? 0),
    [sites, noSite],
  );

  const update = (patch: Partial<ActivityOverlapPageFilters>) =>
    onChange({ ...filters, ...patch });

  return (
    <ControlBar chips={chips} onClearAll={onClearAll}>
      <ControlField label="Label A">
        <SpeciesPicker
          projectId={projectId}
          value={filters.speciesA}
          onChange={(value) => update({ speciesA: value })}
          placeholder="Pick a label"
          siteIds={filters.siteIds}
          dateFrom={filters.dateFrom ?? undefined}
          dateTo={filters.dateTo ?? undefined}
          excludeValue={filters.speciesB}
          swatchColor={slotColors.a}
        />
      </ControlField>

      <ControlField label="Label B">
        <SpeciesPicker
          projectId={projectId}
          value={filters.speciesB}
          onChange={(value) => update({ speciesB: value })}
          placeholder="Pick a second label"
          siteIds={filters.siteIds}
          dateFrom={filters.dateFrom ?? undefined}
          dateTo={filters.dateTo ?? undefined}
          excludeValue={filters.speciesA}
          swatchColor={slotColors.b}
        />
      </ControlField>

      <ControlField label="Sites">
        <MultiSelect
          options={siteOptions}
          value={filters.siteIds}
          onChange={(siteIds) => update({ siteIds })}
          placeholder="All sites"
          searchPlaceholder="Search sites..."
          emptyMessage="No sites found."
          summary={(n) => `${n} site${n > 1 ? "s" : ""}`}
        />
      </ControlField>

      <ControlField label="Date range">
        <DateRangePicker
          from={filters.dateFrom}
          to={filters.dateTo}
          onChange={({ from, to }) =>
            update({ dateFrom: from ?? null, dateTo: to ?? null })
          }
        />
      </ControlField>

      <ControlField label="Time axis">
        <SegmentedControl
          options={[
            { value: "clock", title: "Clock time", icon: <Clock className="h-4 w-4" /> },
            { value: "sun", title: "Sun time", icon: <Sun className="h-4 w-4" /> },
          ]}
          value={filters.timeAxis}
          onChange={(v) => update({ timeAxis: v as TimeAxis })}
        />
      </ControlField>
    </ControlBar>
  );
}
