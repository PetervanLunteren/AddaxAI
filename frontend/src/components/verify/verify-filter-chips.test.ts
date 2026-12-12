import { describe, expect, it } from "vitest";

import type { SequenceFilterParams } from "../../api/types";
import { verifyChips, verifyMoreActiveCount } from "./verify-filter-chips";

const siteNames = { s1: "North ridge" };

function labels(filters: SequenceFilterParams, options = {}): string[] {
  return verifyChips(filters, () => {}, { siteNames, ...options }).map((c) => c.label);
}

describe("verifyChips", () => {
  it("has no chip for the page's resting verification value", () => {
    // Counts rests on "all", the Labels page on "unverified".
    expect(labels({ verification: "all" })).toEqual([]);
    expect(labels({ verification: "unverified" }, { verificationDefault: "unverified" })).toEqual(
      [],
    );
  });

  it("shows a verification value the page does not rest on", () => {
    expect(labels({ verification: "verified" })).toEqual(["Verified"]);
    expect(labels({ verification: "all" }, { verificationDefault: "unverified" })).toEqual(["All"]);
  });

  it("uses the page's own words for the verification chip", () => {
    const chips = labels(
      { verification: "verified" },
      { verificationLabels: { verified: "Confirmed", unverified: "Unconfirmed" } },
    );
    expect(chips).toEqual(["Confirmed"]);
  });

  it("has no chip for the page's resting empty value", () => {
    expect(labels({ empty: "hide" })).toEqual([]);
    expect(labels({ empty: "all" }, { emptyDefault: "all" })).toEqual([]);
    expect(labels({ empty: "hide" }, { emptyDefault: "all" })).toEqual(["Hiding empty"]);
  });

  it("has no empty chip on a view that does not filter on empty", () => {
    expect(labels({ empty: "show_only" }, { showEmpty: false })).toEqual([]);
  });

  it("says what a confidence range filters: a floor, a ceiling or both", () => {
    expect(labels({ min_confidence: 0.4 })).toEqual(["Det: ≥ 40%"]);
    expect(labels({ max_confidence: 0.9 })).toEqual(["Det: ≤ 90%"]);
    expect(labels({ min_confidence: 0.4, max_confidence: 0.9 })).toEqual(["Det: 40 – 90%"]);
    expect(labels({ min_label_confidence: 0.5 })).toEqual(["Cls: ≥ 50%"]);
  });

  it("leaves no empty site list behind when the last site chip goes", () => {
    let next: SequenceFilterParams | undefined;
    const chips = verifyChips({ site_ids: ["s1"], date_from: "2026-01-01" }, (n) => (next = n), {
      siteNames,
    });
    expect(chips.map((c) => c.label)).toEqual(["Site: North ridge", "From: 2026-01-01"]);
    chips[0].onRemove();
    expect(next).toEqual({ site_ids: undefined, date_from: "2026-01-01" });
  });
});

describe("verifyMoreActiveCount", () => {
  const everything = { showLikedFlagged: true, showClassification: true };

  it("is zero without a filter under More", () => {
    // Sites, dates, labels and verification sit in the bar itself.
    const inBar: SequenceFilterParams = {
      site_ids: ["s1"],
      date_from: "2026-01-01",
      labels: ["a"],
      verification: "verified",
    };
    expect(verifyMoreActiveCount(inBar, everything)).toBe(0);
  });

  it("counts each filter under More once", () => {
    const filters: SequenceFilterParams = {
      favorited: "favorited",
      flagged: "not_flagged",
      empty: "show_only",
      min_confidence: 0.4,
      max_confidence: 0.9,
      min_label_confidence: 0.5,
    };
    expect(verifyMoreActiveCount(filters, everything)).toBe(5);
  });

  it("does not count a resting value", () => {
    expect(verifyMoreActiveCount({ favorited: "all", flagged: "all", empty: "hide" }, everything)).toBe(0);
    expect(verifyMoreActiveCount({ empty: "all" }, { ...everything, emptyDefault: "all" })).toBe(0);
  });

  it("does not count what the view does not show", () => {
    const filters: SequenceFilterParams = {
      favorited: "favorited",
      empty: "show_only",
      min_label_confidence: 0.5,
    };
    const view = { showLikedFlagged: false, showClassification: false, showEmpty: false };
    expect(verifyMoreActiveCount(filters, view)).toBe(0);
  });
});
