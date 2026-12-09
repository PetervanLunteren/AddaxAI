import { describe, expect, it } from "vitest";

import type { ModelInfo } from "../api/types";
import { boxesFrom, modelWithoutDetector } from "./box-source";

const model = (fields: Partial<ModelInfo>) => fields as ModelInfo;

describe("boxesFrom", () => {
  it("is the detector when no species model is chosen", () => {
    expect(boxesFrom(undefined)).toBe("detector");
    expect(boxesFrom(null)).toBe("detector");
  });

  it("is the detector for a model that does not say", () => {
    expect(boxesFrom(model({ model_id: "EUR-DF-v1-5" }))).toBe("detector");
  });

  it("is what the model declares", () => {
    expect(boxesFrom(model({ boxes_from: "full_image" }))).toBe("full_image");
    expect(boxesFrom(model({ boxes_from: "self" }))).toBe("self");
  });
});

describe("modelWithoutDetector", () => {
  it("is nothing when a detector runs", () => {
    expect(modelWithoutDetector(undefined)).toBeUndefined();
    expect(modelWithoutDetector(model({ model_id: "EUR-DF-v1-5" }))).toBeUndefined();
    expect(modelWithoutDetector(model({ boxes_from: "detector" }))).toBeUndefined();
  });

  it("is the species model when it makes the boxes without one", () => {
    const whole = model({ model_id: "SAC-DMO-v1", boxes_from: "full_image" });
    const oneStage = model({ model_id: "PYR", boxes_from: "self" });
    expect(modelWithoutDetector(whole)).toBe(whole);
    expect(modelWithoutDetector(oneStage)).toBe(oneStage);
  });
});
