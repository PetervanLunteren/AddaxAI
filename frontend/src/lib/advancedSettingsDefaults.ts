/**
 * Factory defaults for the advanced analysis settings, shared by the project
 * Settings page and the folder-run model step so their "Restore defaults"
 * buttons and "is anything non-default?" checks stay in sync.
 *
 * Scope is the tuning params only. The model/species selection (detection
 * model, classification model, embedding model, country/state, excluded
 * classes) is a deliberate user choice, not a default, so it is intentionally
 * excluded. The detector especially: it decides the data type
 * (lib/data-type.ts), and restoring it to MegaDetector turned an underwater
 * run back into a camera trap one. The rollup threshold is fixed policy
 * (backend app/core/confidence.py), not a setting, so it is not here.
 */

import { t } from "i18next";
import {
  DEFAULT_CLASSIFICATION_GATE,
  DEFAULT_COUNTING_THRESHOLD,
} from "./confidence";
import { toApiModelId } from "./model-id";
import type {
  FieldValues,
  Path,
  PathValue,
  UseFormSetValue,
} from "react-hook-form";

export const ADVANCED_SETTINGS_DEFAULTS = {
  video_fps: 3.0,
  media_filter: "all",
  counting_threshold: DEFAULT_COUNTING_THRESHOLD,
  classification_gate: DEFAULT_CLASSIFICATION_GATE,
  sequence_smoothing: true,
  smoothing_strength: "normal",
  taxonomic_rollup: true,
  independence_interval: 1800,
  detection_batch_size: null,
  classification_batch_size: null,
  embedding_batch_size: null,
  detection_augment: false,
  detection_image_size: null,
} as const;

/**
 * Choices for the "Video frame rate" select, shared by the project Settings
 * page and the folder-run model step so they can't drift. Values are the
 * sampling rate in fps; the sub-1 range is labelled as "1 frame every N
 * seconds" because it reads clearer than a fractional fps.
 */
/**
 * Choices for the "Media to analyse" select, shared by the project Settings
 * page and the folder-run model step. Values match Project.media_filter on the
 * backend ("all" | "images" | "videos"); the labels say which media the
 * detector reads, not which it ignores, because that is the thing being
 * chosen.
 */
export const MEDIA_FILTER_OPTIONS: readonly { value: string; label: string }[] =
  [
    { value: "all", label: t("settings.media.all", "Images and videos") },
    { value: "images", label: t("settings.media.images", "Only images") },
    { value: "videos", label: t("settings.media.videos", "Only videos") },
  ];

export const VIDEO_FPS_OPTIONS: readonly { value: string; label: string }[] = [
  { value: "0.1", label: t("settings.fps.every10", "1 frame every 10 seconds") },
  { value: "0.25", label: t("settings.fps.every4", "1 frame every 4 seconds") },
  { value: "0.5", label: t("settings.fps.every2", "1 frame every 2 seconds") },
  { value: "1", label: t("settings.fps.one", "1 frame per second") },
  { value: "2", label: t("settings.fps.two", "2 frames per second") },
  { value: "3", label: t("settings.fps.three", "3 frames per second") },
  { value: "4", label: t("settings.fps.four", "4 frames per second") },
  { value: "10", label: t("settings.fps.ten", "10 frames per second") },
];

type AdvancedKey = keyof typeof ADVANCED_SETTINGS_DEFAULTS;

/** Settings that only do something with a classification model. Their
 *  rows are hidden without one, so a value left over from an earlier run
 *  with a classifier (smoothing off, say) is not a deviation the user can
 *  see or needs to hear about: an underwater form used to announce
 *  "1 custom setting" with every visible row at its default. */
const CLASSIFIER_ONLY_KEYS: ReadonlySet<AdvancedKey> = new Set<AdvancedKey>([
  "sequence_smoothing",
  "smoothing_strength",
  "taxonomic_rollup",
  "classification_batch_size",
]);

const ADVANCED_KEYS = Object.keys(ADVANCED_SETTINGS_DEFAULTS) as AdvancedKey[];

/** Which advanced settings in `values` deviate from their default.
 *
 * Keys absent from `values` are skipped: not every consumer form carries
 * every advanced setting (the folder-run setup step has no
 * counting_threshold; that lives on the project Settings page only).
 * So are the classifier-only settings while `values` names no
 * classification model (`CLASSIFIER_ONLY_KEYS`).
 *
 * Settings persist across runs by design (see lib/folderRunSettings: run 2
 * starts identical to run 1), so a value changed once for a test silently
 * governs every later run. Callers use the count to say so up front, while
 * the advanced section is still collapsed. */
export function advancedNonDefaultKeys(
  values: Record<string, unknown>,
): AdvancedKey[] {
  const hasClassifier = !!toApiModelId(
    values.classification_model_id as string | null | undefined,
  );
  return ADVANCED_KEYS.filter(
    (key) =>
      key in values &&
      values[key] !== ADVANCED_SETTINGS_DEFAULTS[key] &&
      (hasClassifier || !CLASSIFIER_ONLY_KEYS.has(key)),
  );
}

/** True if any advanced setting in `values` deviates from its default.
 * One comparison rule, shared with `advancedNonDefaultKeys`. */
export function isAnyAdvancedNonDefault(values: Record<string, unknown>): boolean {
  return advancedNonDefaultKeys(values).length > 0;
}

/**
 * Reset every advanced setting to its default via the form's setValue. Marks
 * fields dirty so the change is treated like any other edit (the user still
 * has to save / run to apply it). The form `T` must carry these field names;
 * the casts are safe because every consumer's schema includes them.
 */
export function restoreAdvancedDefaults<T extends FieldValues>(
  setValue: UseFormSetValue<T>,
): void {
  for (const key of ADVANCED_KEYS) {
    setValue(
      key as Path<T>,
      ADVANCED_SETTINGS_DEFAULTS[key] as PathValue<T, Path<T>>,
      { shouldDirty: true },
    );
  }
}
