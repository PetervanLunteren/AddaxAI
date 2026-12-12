import { describe, expect, it } from "vitest";
import { dateChips, labelChips, siteChips } from "./filter-chips";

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

describe("siteChips", () => {
  const sites = { s1: "North ridge", s2: "River" };

  it("names each site when one or two are picked", () => {
    const chips = siteChips(["s1", "s2"], sites, () => {});
    expect(chips.map((c) => c.label)).toEqual(["Site: North ridge", "Site: River"]);
  });

  it("removes only its own site", () => {
    let next: string[] | undefined;
    siteChips(["s1", "s2"], sites, (n) => (next = n))[1].onRemove();
    expect(next).toEqual(["s1"]);
  });

  it("folds three or more into one chip that clears them all", () => {
    let next: string[] | undefined;
    const chips = siteChips(["s1", "s2", "s3"], sites, (n) => (next = n));
    expect(chips.map((c) => c.label)).toEqual(["3 sites"]);
    chips[0].onRemove();
    expect(next).toEqual([]);
  });

  it("has no chip without a site filter", () => {
    expect(siteChips(undefined, sites, () => {})).toEqual([]);
    expect(siteChips([], sites, () => {})).toEqual([]);
  });
});

describe("dateChips", () => {
  it("gives each end of the range its own chip", () => {
    const chips = dateChips("2026-01-01", "2026-02-01", () => {}, () => {});
    expect(chips.map((c) => c.label)).toEqual(["From: 2026-01-01", "To: 2026-02-01"]);
  });

  it("shows only the end that is set, and clears that end", () => {
    let cleared = "";
    const chips = dateChips(null, "2026-02-01", () => (cleared = "from"), () => (cleared = "to"));
    expect(chips.map((c) => c.label)).toEqual(["To: 2026-02-01"]);
    chips[0].onRemove();
    expect(cleared).toBe("to");
  });
});
