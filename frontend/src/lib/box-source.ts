/**
 * Where the boxes for a species model come from.
 *
 * Every classification model answers this in the catalog (`boxes_from`):
 *
 * - "detector": the project's detector finds the animals and the model
 *   names the species in each box. Every crop classifier, and no model.
 * - "full_image": the model labels the whole frame, so no detector runs
 *   and none of the detection settings apply.
 * - "self": the model finds the animals and names the species in one
 *   step. No separate detector runs, but the detection settings do
 *   apply, to this model, and no crops are classified afterwards.
 *
 * The three setup forms read it here, so they treat the detector row the
 * same way. The backend twin is `app/ml/box_source.py`.
 */

import type { ModelInfo } from "../api/types";

export type BoxSource = "detector" | "full_image" | "self";

export function boxesFrom(model: ModelInfo | null | undefined): BoxSource {
  return model?.boxes_from ?? "detector";
}

/** The chosen species model when it runs without the project's detector,
 *  else `undefined`. The forms show `NoDetectorNotice` for it in place of
 *  the detector picker, and do not wait for the detector to be set up. */
export function modelWithoutDetector(
  model: ModelInfo | null | undefined,
): ModelInfo | undefined {
  return model && boxesFrom(model) !== "detector" ? model : undefined;
}
