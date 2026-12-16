import { t } from "i18next";
import { Callout } from "@/components/ui/callout";
import type { ModelInfo } from "@/api/types";

/**
 * Stands in for the detection model picker when the chosen species model
 * does not take its boxes from a detector: a full-image model, or one
 * that finds the animals itself (`lib/box-source.ts`). A greyed-out
 * picker still showed a detector and its "Model details" link, which
 * reads as if that detector played a part. One sentence that is true for
 * both kinds, in the same card as NoClassifierNotice.
 */
export function NoDetectorNotice({ model }: { model: ModelInfo }) {
  return (
    <Callout variant="info" size="compact">
      {t("models.noDetector", "{{model}} does not use a detection model, so there is nothing to choose here.", {
        model: model.friendly_name,
      })}
    </Callout>
  );
}
