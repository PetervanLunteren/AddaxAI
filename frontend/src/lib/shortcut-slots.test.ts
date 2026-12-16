import { describe, expect, it } from "vitest";

import { withCurrentName, withoutSlot } from "./shortcut-slots";

describe("withCurrentName", () => {
  it("names a detector class again, saved in another language", () => {
    const saved = { value: "animal", displayName: "Dier", category: "animal", label: null };
    expect(withCurrentName(saved).displayName).toBe("Animal");
  });

  it("keeps the name of a species", () => {
    const saved = { value: "vulpes vulpes", displayName: "Red fox", label: "vulpes vulpes" };
    expect(withCurrentName(saved)).toEqual(saved);
  });
});

describe("withoutSlot", () => {
  it("removes one key and leaves the others on their numbers", () => {
    expect(withoutSlot({ 1: "moose", 2: "elk", 3: "giraffe" }, 2)).toEqual({
      1: "moose",
      3: "giraffe",
    });
  });

  it("does not change the slots it was given", () => {
    const labels = { 1: "moose" };
    expect(withoutSlot(labels, 1)).toEqual({});
    expect(labels).toEqual({ 1: "moose" });
  });
});
