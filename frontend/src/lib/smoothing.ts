import { t } from "i18next";
import type { CaptionedOption } from "../components/ui/captioned-select";

/**
 * Smoothing dropdown options, shared by the project settings and folder-run
 * forms so the wording and order stay identical (one source of truth).
 *
 * "off" maps to sequence_smoothing=false at each call site; the other three set
 * smoothing_strength (matching the `mild | normal | aggressive` enum and the
 * backend SMOOTHING_PRESETS).
 */
export const SMOOTHING_LEVELS: readonly CaptionedOption[] = [
  {
    value: "off",
    label: t("smoothing.off", "Off"),
    caption: t("smoothing.offHelp", "Keeps the AI's labels as is, outliers included."),
  },
  {
    value: "mild",
    label: t("smoothing.mild", "Mild"),
    caption: t("smoothing.mildHelp", "Fixes only the clearest outliers."),
  },
  {
    value: "normal",
    label: t("smoothing.normal", "Normal"),
    caption: t("smoothing.normalHelp", "A good default for most projects."),
  },
  {
    value: "aggressive",
    label: t("smoothing.aggressive", "Aggressive"),
    caption:
      t("smoothing.aggressiveHelp", "Replaces more outliers with the dominant species. Best when multi-species sequences are rare."),
  },
];
