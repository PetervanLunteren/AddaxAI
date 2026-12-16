/**
 * The controls under More on the verify tabs: the rare filters that
 * don't justify a permanent cell in the bar. Liked / flagged / empty
 * (Sequences and Files only) plus the detection / classification
 * confidence ranges (every tab). Sort is not a filter and lives in the
 * second toolbar instead.
 *
 * Only the fields: `ControlBar` owns the button and the popover, and
 * `verifyMoreActiveCount` the number on the button.
 */

import { t } from "i18next";
import type { ReactNode } from "react";

import { ControlField } from "../ui/control-bar";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "../ui/select";
import { ConfidenceRangeFilter } from "./ConfidenceRangeFilter";
import type {
  EmptyFilter,
  SequenceFilterParams,
  FavoritedFilter,
  FlaggedFilter,
} from "../../api/types";

interface VerifyMoreFieldsProps {
  filters: SequenceFilterParams;
  onChange: (next: SequenceFilterParams) => void;
  /** Project's counting_threshold; the det slider's resting floor. */
  detectionFloor?: number;
  /** Whether the det slider's low handle stops at the floor ("clamp",
   * Counts) or goes down the full scale ("open", Labels). */
  confidenceFloorMode?: "clamp" | "open";
  /** Reason shown while the handle rests on a clamped floor. */
  clampReason?: ReactNode;
  /** When false, the classification slider is hidden (no cls model). */
  showClassification?: boolean;
  /** Lowest classification confidence in the project (data-driven cls
   * slider clamp); null / undefined = no classifications yet. */
  minLabelConfidence?: number | null;
  /** Render the liked / flagged selects (and, unless `showEmpty` says
   *  otherwise, the empty select). False on Detections. */
  showLikedFlaggedEmpty?: boolean;
  /** Render the empty select. The Files tab wants it without liked /
   *  flagged. Defaults to `showLikedFlaggedEmpty`. */
  showEmpty?: boolean;
  /** The resting value of the empty select. Choosing it clears the
   *  filter and it never counts as active. Counts "hide", Files "all". */
  emptyDefault?: EmptyFilter;
}

export function VerifyMoreFields({
  filters,
  onChange,
  detectionFloor = 0,
  confidenceFloorMode = "clamp",
  clampReason,
  showClassification = false,
  minLabelConfidence,
  showLikedFlaggedEmpty = true,
  showEmpty = showLikedFlaggedEmpty,
  emptyDefault = "hide",
}: VerifyMoreFieldsProps) {
  return (
    <>
      {showLikedFlaggedEmpty && (
        <>
          <ControlField label={t("verifyFilter.option.liked", "Liked")}>
            <Select
              value={filters.favorited ?? "all"}
              onValueChange={(v) =>
                onChange({
                  ...filters,
                  favorited: v === "all" ? undefined : (v as FavoritedFilter),
                })
              }
            >
              <SelectTrigger size="bar">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">{t("verifyFilter.option.all", "All")}</SelectItem>
                <SelectItem value="favorited">{t("verifyFilter.option.liked", "Liked")}</SelectItem>
                <SelectItem value="not_favorited">{t("verifyFilter.option.notLiked", "Not liked")}</SelectItem>
              </SelectContent>
            </Select>
          </ControlField>

          <ControlField label={t("verifyFilter.option.flagged", "Flagged")}>
            <Select
              value={filters.flagged ?? "all"}
              onValueChange={(v) =>
                onChange({
                  ...filters,
                  flagged: v === "all" ? undefined : (v as FlaggedFilter),
                })
              }
            >
              <SelectTrigger size="bar">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">{t("verifyFilter.option.all", "All")}</SelectItem>
                <SelectItem value="flagged">{t("verifyFilter.option.flagged", "Flagged")}</SelectItem>
                <SelectItem value="not_flagged">{t("verifyFilter.option.notFlagged", "Not flagged")}</SelectItem>
              </SelectContent>
            </Select>
          </ControlField>
        </>
      )}

      {showEmpty && (
        <ControlField label={t("common.empty", "Empty")}>
          <Select
            value={filters.empty ?? emptyDefault}
            onValueChange={(v) =>
              onChange({
                ...filters,
                // Choosing the page default clears the filter (a
                // default is not a filter); anything else is explicit.
                empty: v === emptyDefault ? undefined : (v as EmptyFilter),
              })
            }
          >
            <SelectTrigger size="bar">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">{t("verifyFilter.option.all", "All")}</SelectItem>
              <SelectItem value="show_only">{t("verifyFilter.option.showEmpty", "Show only empty")}</SelectItem>
              <SelectItem value="hide">{t("verifyFilter.option.hideEmpty", "Hide empty")}</SelectItem>
            </SelectContent>
          </Select>
        </ControlField>
      )}

      <ConfidenceRangeFilter
        filters={filters}
        onChange={onChange}
        detectionFloor={detectionFloor}
        floorMode={confidenceFloorMode}
        clampReason={clampReason}
        showClassification={showClassification}
        minLabelConfidence={minLabelConfidence}
      />
    </>
  );
}
