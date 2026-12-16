/**
 * The one control of the find similar view: how many look-alikes to show.
 *
 * A count down the ranked list, not a similarity score (see
 * `lib/find-similar.ts`). The list is loaded once, so dragging only cuts
 * it and nothing is asked of the backend.
 */

import { t } from "i18next";
import {
  SIMILAR_COUNT_MAX,
  SIMILAR_COUNT_MIN,
  SIMILAR_COUNT_STEP,
} from "../../lib/find-similar";
import { formatNumber } from "../../lib/numbers";
import { Slider } from "../ui/slider";

interface FindSimilarControlsProps {
  /** The slider's position: the most cards to show. */
  count: number;
  /** How many are on screen, fewer than `count` when the list runs out. */
  shown: number;
  onCountChange: (count: number) => void;
}

export function FindSimilarControls({
  count,
  shown,
  onCountChange,
}: FindSimilarControlsProps) {
  return (
    <div
      data-testid="find-similar-controls"
      className="flex flex-wrap items-center gap-x-4 gap-y-2 px-1 pb-4"
    >
      <span className="text-sm text-muted-foreground">{t("labels.similar.fewer", "Fewer")}</span>
      <Slider
        className="w-64"
        min={SIMILAR_COUNT_MIN}
        max={SIMILAR_COUNT_MAX}
        step={SIMILAR_COUNT_STEP}
        value={[count]}
        onValueChange={([next]) => onCountChange(next)}
        aria-label={t("labels.similar.howMany", "How many similar crops to show")}
      />
      <span className="text-sm text-muted-foreground">{t("labels.similar.more", "More")}</span>
      <span className="text-sm" data-testid="find-similar-count">
        {t("labels.similar.showing", "Showing the {{number}} most similar", {
          count: shown,
          number: formatNumber(shown),
        })}
      </span>
    </div>
  );
}
