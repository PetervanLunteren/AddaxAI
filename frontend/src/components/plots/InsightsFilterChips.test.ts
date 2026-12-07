import { describe, expect, it } from "vitest";
import { labelChips } from "./InsightsFilterChips";

const names = { a: "Wild turkey", b: "Springbok" };

describe("labelChips", () => {
  it("names each label when one or two are picked", () => {
    const chips = labelChips(["a", "b"], names, () => {});
    expect(chips.map((c) => c.label)).toEqual(["Wild turkey", "Springbok"]);
  });

  it("never shows the id of a label the project no longer has", () => {
    // The last box of a label was relabelled while the filter was on.
    const chips = labelChips(["gone-id"], names, () => {});
    expect(chips.map((c) => c.label)).toEqual(["1 label"]);
  });

  it("removes only its own label", () => {
    let next: string[] | undefined;
    labelChips(["a", "b"], names, (n) => (next = n))[0].onRemove();
    expect(next).toEqual(["b"]);
  });

  it("folds three or more into one chip", () => {
    const chips = labelChips(["a", "b", "c"], names, () => {});
    expect(chips.map((c) => c.label)).toEqual(["3 labels"]);
  });
});
