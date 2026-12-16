/**
 * Control bar for the Insights → Activity overlap page. Five cells:
 *   Label A | Label B | Sites | Date range | Time axis
 *
 * All state is controlled via props; the parent page owns the filter
 * values and persists them (URL for data filters, URL for the axis
 * and bands-visible flags).
 */

import { t } from "i18next";
import type { FilterChip } from "../../lib/filter-chips";
import { Clock, Sun } from "lucide-react";

import { SitesField } from "../sites/SitesField";
import { ControlBar, ControlField } from "../ui/control-bar";
import { DateRangePicker } from "../ui/date-range-picker";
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

  const update = (patch: Partial<ActivityOverlapPageFilters>) =>
    onChange({ ...filters, ...patch });

  return (
    <ControlBar chips={chips} onClearAll={onClearAll}>
      <ControlField label={t("overlap.filter.labelA", "Label A")}>
        <SpeciesPicker
          projectId={projectId}
          value={filters.speciesA}
          onChange={(value) => update({ speciesA: value })}
          placeholder={t("overlap.filter.pick", "Pick a label")}
          siteIds={filters.siteIds}
          dateFrom={filters.dateFrom ?? undefined}
          dateTo={filters.dateTo ?? undefined}
          excludeValue={filters.speciesB}
          swatchColor={slotColors.a}
        />
      </ControlField>

      <ControlField label={t("overlap.filter.labelB", "Label B")}>
        <SpeciesPicker
          projectId={projectId}
          value={filters.speciesB}
          onChange={(value) => update({ speciesB: value })}
          placeholder={t("overlap.filter.pickSecond", "Pick a second label")}
          siteIds={filters.siteIds}
          dateFrom={filters.dateFrom ?? undefined}
          dateTo={filters.dateTo ?? undefined}
          excludeValue={filters.speciesA}
          swatchColor={slotColors.b}
        />
      </ControlField>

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

      <ControlField label={t("overlap.filter.timeAxis", "Time axis")}>
        <SegmentedControl
          options={[
            { value: "clock", title: t("overlap.filter.clockTime", "Clock time"), icon: <Clock className="h-4 w-4" /> },
            { value: "sun", title: t("overlap.filter.sunTime", "Sun time"), icon: <Sun className="h-4 w-4" /> },
          ]}
          value={filters.timeAxis}
          onChange={(v) => update({ timeAxis: v as TimeAxis })}
        />
      </ControlField>
    </ControlBar>
  );
}
