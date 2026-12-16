/**
 * The filter chips of the Counts and Labels pages, and what counts as
 * an active filter there.
 *
 * Pure: `VerifyFilterBar` hands the list to `ControlBar`, which draws it.
 */

import { t } from "i18next";
import type { EmptyFilter, SequenceFilterParams } from "../../api/types";
import {
  dateChips,
  labelChips,
  siteChips,
  type FilterChip,
} from "../../lib/filter-chips";
import { formatPercent } from "../../lib/numbers";

/** True when any user filter is set on these params. Shared by every
 *  verify tab so the chip row and "no results" copy stay in sync with
 *  the chips this component actually renders. `emptyDefault` is the
 *  page's resting empty value (Counts "hide", Files "all"). */
export function hasAnyActiveFilter(
  filters: SequenceFilterParams,
  emptyDefault: EmptyFilter = "hide",
): boolean {
  return (
    (filters.site_ids?.length ?? 0) > 0 ||
    !!filters.date_from ||
    !!filters.date_to ||
    (filters.labels?.length ?? 0) > 0 ||
    (!!filters.verification && filters.verification !== "all") ||
    (!!filters.flagged && filters.flagged !== "all") ||
    (!!filters.favorited && filters.favorited !== "all") ||
    (!!filters.empty && filters.empty !== emptyDefault) ||
    filters.min_confidence !== undefined ||
    filters.max_confidence !== undefined ||
    filters.min_label_confidence !== undefined ||
    filters.max_label_confidence !== undefined
  );
}

/** What a view shows and where its filters rest. A resting value is
 *  not a filter: it has no chip and does not count. */
interface VerifyFilterView {
  /** The page's default verification value. Counts "all", the Labels
   *  page "unverified". */
  verificationDefault?: string;
  /** The page's default empty value. Counts "hide", the Files tab "all". */
  emptyDefault?: EmptyFilter;
  /** Whether this view acts on the empty filter at all. The Detections
   *  tab shares the Files tab's URL state but filters per box, where
   *  "empty" means nothing, so a chip there would claim a filtering
   *  that is not happening. */
  showEmpty?: boolean;
}

interface VerifyChipOptions extends VerifyFilterView {
  siteNames: Record<string, string>;
  displayLabels?: Record<string, string>;
  /** Project counting_threshold: where the detection range starts when
   *  only its top is set. */
  detectionFloor?: number;
  /** Override the verification chip wording (the Counts page uses
   *  "Confirmed" / "Unconfirmed"; defaults to "Verified" / "Unverified"). */
  verificationLabels?: Record<string, string>;
}

const VERIFICATION_LABELS: Record<string, string> = {
  verified: t("common.verified", "Verified"),
  unverified: t("verifyFilter.option.unverified", "Unverified"),
  // Only ever a chip on the Labels page, where "unverified" is the
  // default and showing everything is the explicit deviation.
  all: t("verifyFilter.option.all", "All"),
};

const FLAGGED_LABELS: Record<string, string> = {
  flagged: t("verifyFilter.option.flagged", "Flagged"),
  not_flagged: t("verifyFilter.option.notFlagged", "Not flagged"),
};

const FAVORITED_LABELS: Record<string, string> = {
  favorited: t("verifyFilter.option.liked", "Liked"),
  not_favorited: t("verifyFilter.option.notLiked", "Not liked"),
};

const EMPTY_LABELS: Record<string, string> = {
  show_only: t("verifyFilter.chip.emptyOnly", "Empty only"),
  all: t("verifyFilter.chip.withEmpty", "Including empty"),
  // Only ever a chip on the Files tab, where "all" is the default.
  hide: t("verifyFilter.chip.withoutEmpty", "Hiding empty"),
};

export function verifyChips(
  filters: SequenceFilterParams,
  onChange: (filters: SequenceFilterParams) => void,
  {
    siteNames,
    displayLabels,
    detectionFloor = 0,
    verificationDefault = "all",
    emptyDefault = "hide",
    showEmpty = true,
    verificationLabels = VERIFICATION_LABELS,
  }: VerifyChipOptions,
): FilterChip[] {
  const chips: FilterChip[] = [
    ...siteChips(filters.site_ids, siteNames, (next) =>
      onChange({ ...filters, site_ids: next.length ? next : undefined }),
    ),
    ...dateChips(
      filters.date_from,
      filters.date_to,
      () => onChange({ ...filters, date_from: undefined }),
      () => onChange({ ...filters, date_to: undefined }),
    ),
  ];

  // Label chips, the same ones the Insights pages show
  chips.push(
    ...labelChips(filters.labels, displayLabels, (next) =>
      onChange({ ...filters, labels: next.length ? next : undefined }),
    ),
  );

  // Verification chip
  if (filters.verification && filters.verification !== verificationDefault) {
    chips.push({
      key: "verification",
      label: verificationLabels[filters.verification] ?? filters.verification,
      onRemove: () => onChange({ ...filters, verification: undefined }),
    });
  }

  // Favorited chip
  if (filters.favorited && filters.favorited !== "all") {
    chips.push({
      key: "favorited",
      label: FAVORITED_LABELS[filters.favorited] ?? filters.favorited,
      onRemove: () => onChange({ ...filters, favorited: undefined }),
    });
  }

  // Flagged chip
  if (filters.flagged && filters.flagged !== "all") {
    chips.push({
      key: "flagged",
      label: FLAGGED_LABELS[filters.flagged] ?? filters.flagged,
      onRemove: () => onChange({ ...filters, flagged: undefined }),
    });
  }

  // Empty chip. The page default renders no chip — a default is not a
  // filter. Only a deviation shows, and removing it clears the filter,
  // which the page resolves back to its default. A view the filter is
  // inert on (`showEmpty` false) shows no chip either, so a chip never
  // claims a filtering that is not happening.
  if (showEmpty && filters.empty && filters.empty !== emptyDefault) {
    chips.push({
      key: "empty",
      label: EMPTY_LABELS[filters.empty] ?? filters.empty,
      onRemove: () => onChange({ ...filters, empty: undefined }),
    });
  }

  // Detection-confidence range chip
  const detMin = filters.min_confidence;
  const detMax = filters.max_confidence;
  if (detMin !== undefined || detMax !== undefined) {
    const lo = Math.round((detMin ?? detectionFloor) * 100);
    const hi = Math.round((detMax ?? 1) * 100);
    // Say what is actually filtered: a floor alone reads "≥", not a
    // range whose top is a 100% nobody set (the Files tab only has the
    // floor, and on Detections an untouched high handle is no ceiling).
    const label =
      detMax === undefined
        ? t("verifyFilter.chip.detectionFrom", "Det: ≥ {{percent}}", { percent: formatPercent(lo / 100) })
        : detMin === undefined
          ? t("verifyFilter.chip.detectionTo", "Det: ≤ {{percent}}", { percent: formatPercent(hi / 100) })
          : t("verifyFilter.chip.detectionRange", "Det: {{from}} – {{to}}", { from: lo, to: formatPercent(hi / 100) });
    chips.push({
      key: "det-confidence",
      label,
      onRemove: () =>
        onChange({
          ...filters,
          min_confidence: undefined,
          max_confidence: undefined,
        }),
    });
  }

  // Classification-confidence range chip
  const clsMin = filters.min_label_confidence;
  const clsMax = filters.max_label_confidence;
  if (clsMin !== undefined || clsMax !== undefined) {
    const lo = Math.round((clsMin ?? 0) * 100);
    const hi = Math.round((clsMax ?? 1) * 100);
    const label =
      clsMax === undefined
        ? t("verifyFilter.chip.classificationFrom", "Cls: ≥ {{percent}}", { percent: formatPercent(lo / 100) })
        : clsMin === undefined
          ? t("verifyFilter.chip.classificationTo", "Cls: ≤ {{percent}}", { percent: formatPercent(hi / 100) })
          : t("verifyFilter.chip.classificationRange", "Cls: {{from}} – {{to}}", { from: lo, to: formatPercent(hi / 100) });
    chips.push({
      key: "cls-confidence",
      label,
      onRemove: () =>
        onChange({
          ...filters,
          min_label_confidence: undefined,
          max_label_confidence: undefined,
        }),
    });
  }

  return chips;
}

/** How many filters under More are set, for the count on its button.
 *  `showLikedFlagged` and `showClassification` say which of them the
 *  view has. */
export function verifyMoreActiveCount(
  filters: SequenceFilterParams,
  {
    showLikedFlagged,
    showClassification,
    showEmpty = true,
    emptyDefault = "hide",
  }: VerifyFilterView & { showLikedFlagged: boolean; showClassification: boolean },
): number {
  const set = [
    showLikedFlagged && !!filters.favorited && filters.favorited !== "all",
    showLikedFlagged && !!filters.flagged && filters.flagged !== "all",
    showEmpty && !!filters.empty && filters.empty !== emptyDefault,
    filters.min_confidence !== undefined || filters.max_confidence !== undefined,
    showClassification &&
      (filters.min_label_confidence !== undefined ||
        filters.max_label_confidence !== undefined),
  ];
  return set.filter(Boolean).length;
}
