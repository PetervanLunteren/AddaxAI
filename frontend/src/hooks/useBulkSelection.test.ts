import { describe, expect, it } from "vitest";

import { keepVisible } from "./useBulkSelection";

describe("keepVisible", () => {
  it("drops the selected rows a filter hides", () => {
    expect([...keepVisible(new Set(["a", "b", "c"]), ["a", "c", "d"])]).toEqual(["a", "c"]);
    expect(keepVisible(new Set(["a"]), []).size).toBe(0);
  });

  it("returns the same set when every selected row is visible", () => {
    const selected = new Set(["a", "b"]);
    expect(keepVisible(selected, ["b", "a", "c"])).toBe(selected);
  });
});
