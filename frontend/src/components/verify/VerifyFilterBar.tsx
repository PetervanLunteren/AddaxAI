/**
 * Control bar for the verify pages.
 *
 *   [ Sites | Date range | Labels | Verified | More ]
 *
 * Both pages fill the same cells. More holds the rare filters (liked /
 * flagged / empty) plus the confidence range sliders, so the bar stays
 * a single row.
 *
 * Page specifics:
 * - Counts (sequences): all slots; `showLikedFlaggedEmpty = true`.
 * - Labels, Detections: same cells, but More only holds
 *   the confidence ranges (`showLikedFlaggedEmpty = false`). Verified
 *   options match (all / unverified / verified).
 * - Labels, Files: as Detections plus the Empty select
 *   (`showEmpty = true`), resting on "all" (`emptyDefault`).
 */

import type { ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";

import { sequencesApi, type LabelCountUnit } from "../../api/sequences";
import { projectQueryOptions } from "../../api/projects";
import { sitesApi } from "../../api/sites";
import { useNoSiteDeployments } from "../../hooks/useNoSiteDeployments";
import { buildSiteNameMap } from "../../lib/filter-chips";
import { buildSiteOptions } from "../../lib/site-filter-options";
import { speciesLabelMap } from "../../lib/species-name-mode";
import { reconcileEmptyFilter } from "../../lib/empty-filter";
import type {
  EmptyFilter,
  SequenceFilterParams,
  VerificationFilter,
} from "../../api/types";
import { ControlBar, ControlField } from "../ui/control-bar";
import { DateRangePicker } from "../ui/date-range-picker";
import { MultiSelect, type MultiSelectOption } from "../ui/multi-select";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "../ui/select";
import { LabelFilterField } from "./LabelFilterField";
import { VerifyMoreFields } from "./VerifyMoreFields";
import { verifyChips, verifyMoreActiveCount } from "./verify-filter-chips";

export interface VerificationOption {
  value: VerificationFilter;
  label: string;
}

const DEFAULT_VERIFICATION_OPTIONS: VerificationOption[] = [
  { value: "all", label: "All" },
  { value: "unverified", label: "Unverified" },
  { value: "verified", label: "Verified" },
];

// The Counts page (countBy="sequence") filters on Sequence.confirmed, so it
// reads "Confirmed" / "Unconfirmed". The shared `verification` param value
// stays verified/unverified; only the display wording changes.
const EVENT_VERIFICATION_OPTIONS: VerificationOption[] = [
  { value: "all", label: "All" },
  { value: "unverified", label: "Unconfirmed" },
  { value: "verified", label: "Confirmed" },
];
const EVENT_VERIFICATION_LABELS: Record<string, string> = {
  verified: "Confirmed",
  unverified: "Unconfirmed",
};

interface VerifyFilterBarProps {
  filters: SequenceFilterParams;
  onChange: (next: SequenceFilterParams) => void;
  projectId: string;
  classificationModelId?: string | null;
  /** Project's counting_threshold; clamps the floor of the det slider. */
  detectionFloor?: number;
  /** Which unit the label counts are aggregated on. */
  countBy?: LabelCountUnit;
  /** Verified dropdown options; defaults to all / unverified / verified. */
  verificationOptions?: VerificationOption[];
  /** Whether More holds the liked / flagged / empty selects. False on the Labels page (those don't apply there). */
  showLikedFlaggedEmpty?: boolean;
  /** Render the Empty select on its own, without liked / flagged. The
   *  Files tab: a file is empty or not, but liked and flagged are sequence
   *  filters there. Defaults to `showLikedFlaggedEmpty`. */
  showEmpty?: boolean;
  /** The page's default empty value, same contract as
   *  `verificationDefault`. Counts rests on "hide", Files on "all". */
  emptyDefault?: EmptyFilter;
  /** Detection-confidence slider floor behaviour: "clamp" (Counts,
   *  stops at the project threshold with a reason) or "open" (Labels,
   *  full scale so the user can dig into the low-confidence tail). */
  confidenceFloorMode?: "clamp" | "open";
  /** The page's default verification value. The select rests on it
   *  when no explicit filter is set, choosing it clears the filter,
   *  and it never renders a chip. Counts defaults to "all"; the
   *  Labels page passes "unverified". */
  verificationDefault?: VerificationFilter;
  /** Whether to render the label filter. False on the Files tab, whose
   *  list query has no label join. */
  showLabels?: boolean;
  /** Caption for the det slider's clamped floor. The default suits the
   * Counts page; Files passes its own with the setting name linked. */
  clampReason?: ReactNode;
}

export function VerifyFilterBar({
  filters,
  onChange: onChangeRaw,
  projectId,
  classificationModelId,
  detectionFloor = 0,
  countBy,
  verificationOptions,
  showLikedFlaggedEmpty = true,
  showEmpty = showLikedFlaggedEmpty,
  emptyDefault = "hide",
  confidenceFloorMode = "clamp",
  verificationDefault = "all",
  showLabels = true,
  clampReason,
}: VerifyFilterBarProps) {
  // Every control goes through here, so "Empty only" and the label and
  // confidence filters can never end up set together.
  const onChange = (next: SequenceFilterParams) =>
    onChangeRaw(reconcileEmptyFilter(filters, next));

  // Sequence scope (Counts page) confirms; detection/file scope (Labels)
  // verifies. Drives the verification filter's wording.
  const isSequenceScope = countBy === "sequence";
  const verOptions =
    verificationOptions ??
    (isSequenceScope ? EVENT_VERIFICATION_OPTIONS : DEFAULT_VERIFICATION_OPTIONS);

  // Folder runs are a single deployment with no site, so the Sites
  // filter is meaningless there. Detect the mode from the project
  // (a cache read, VerifyView already fetches it).
  const { data: project } = useQuery({
    ...projectQueryOptions(projectId),
    enabled: !!projectId,
  });
  const showSites = project?.mode !== "folder_run";

  const { data: sites } = useQuery({
    queryKey: ["sites", projectId],
    queryFn: () => sitesApi.list(projectId),
    enabled: !!projectId && showSites,
  });
  const { data: noSite } = useNoSiteDeployments(projectId);

  const { data: filterOptions } = useQuery({
    queryKey: ["sequence-filter-options", projectId],
    queryFn: () => sequencesApi.getFilterOptions(projectId),
    enabled: !!projectId,
  });


  const siteOptions: MultiSelectOption[] = buildSiteOptions(
    sites,
    noSite?.count ?? 0,
  );

  const chips = verifyChips(filters, onChange, {
    verificationDefault,
    emptyDefault,
    showEmpty,
    siteNames: buildSiteNameMap(sites),
    displayLabels: filterOptions ? speciesLabelMap(filterOptions) : undefined,
    detectionFloor,
    verificationLabels: isSequenceScope ? EVENT_VERIFICATION_LABELS : undefined,
  });

  return (
    <ControlBar
      chips={chips}
      onClearAll={() => onChange({})}
      more={
        <VerifyMoreFields
          filters={filters}
          onChange={onChange}
          detectionFloor={detectionFloor}
          confidenceFloorMode={confidenceFloorMode}
          minLabelConfidence={filterOptions?.min_label_confidence}
          clampReason={
            clampReason ??
            `Counting starts at your "Count detections above" setting ` +
              `(${Math.round(detectionFloor * 100)}%). ` +
              `Adjust it in the project settings.`
          }
          showClassification={!!classificationModelId}
          showLikedFlaggedEmpty={showLikedFlaggedEmpty}
          showEmpty={showEmpty}
          emptyDefault={emptyDefault}
        />
      }
      moreActiveCount={verifyMoreActiveCount(filters, {
        showLikedFlagged: showLikedFlaggedEmpty,
        showClassification: !!classificationModelId,
        showEmpty,
        emptyDefault,
      })}
    >
      {/* Folder runs are a single deployment with no site. */}
      {showSites && (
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
      )}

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

      {showLabels && (
        <ControlField label="Labels">
          <LabelFilterField
            projectId={projectId}
            value={filters.labels}
            onChange={(labels) => onChange({ ...filters, labels })}
            countBy={countBy}
            // What the page sends, defaults included, so the number
            // beside a label is what ticking it alone would show.
            scope={{
              siteIds: filters.site_ids,
              dateFrom: filters.date_from,
              dateTo: filters.date_to,
              verification: filters.verification ?? verificationDefault,
              flagged: showLikedFlaggedEmpty ? filters.flagged : undefined,
              favorited: showLikedFlaggedEmpty ? filters.favorited : undefined,
              // Ticking a label turns "Empty only" off (see
              // `reconcileEmptyFilter`), so count as if it were off.
              empty: showEmpty
                ? filters.empty && filters.empty !== "show_only"
                  ? filters.empty
                  : emptyDefault
                : undefined,
              minConfidence: filters.min_confidence,
              maxConfidence: filters.max_confidence,
              minLabelConfidence: filters.min_label_confidence,
              maxLabelConfidence: filters.max_label_confidence,
            }}
          />
        </ControlField>
      )}

      <ControlField label={isSequenceScope ? "Confirmed" : "Verified"}>
        <Select
          value={filters.verification ?? verificationDefault}
          onValueChange={(v) =>
            onChange({
              ...filters,
              // Choosing the page default clears the filter (a
              // default is not a filter); anything else is explicit.
              verification:
                v === verificationDefault
                  ? undefined
                  : (v as VerificationFilter),
            })
          }
        >
          <SelectTrigger className="h-9 min-h-0 text-sm">
            <span className="truncate">
              <SelectValue />
            </span>
          </SelectTrigger>
          <SelectContent>
            {verOptions.map((opt) => (
              <SelectItem key={opt.value} value={opt.value}>
                {opt.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </ControlField>
    </ControlBar>
  );
}
