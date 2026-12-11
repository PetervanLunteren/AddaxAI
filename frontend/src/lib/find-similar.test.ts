import { describe, expect, it } from "vitest";
import type { DetectionSummary } from "../api/types";
import {
  SIMILAR_COUNT_DEFAULT,
  SIMILAR_COUNT_MAX,
  SIMILAR_FETCH_LIMIT,
  similarNeedsRefill,
  similarOpen,
} from "./find-similar";

const card = (id: string, verified = false) =>
  ({ detection_id: id, verified }) as DetectionSummary;

const ids = (cards: DetectionSummary[]) => cards.map((d) => d.detection_id);

describe("similarOpen", () => {
  it("puts the example first, then the results in rank order", () => {
    const open = similarOpen(card("example"), [card("near"), card("far")]);
    expect(ids(open)).toEqual(["example", "near", "far"]);
  });

  it("drops cards that have their verdict, keeping the order", () => {
    const open = similarOpen(card("example"), [
      card("near", true),
      card("middle"),
      card("far", true),
      card("farthest"),
    ]);
    expect(ids(open)).toEqual(["example", "middle", "farthest"]);
  });

  it("drops the example once it is verified, like any other card", () => {
    const open = similarOpen(card("example", true), [card("near")]);
    expect(ids(open)).toEqual(["near"]);
  });

  it("is empty when nothing is left", () => {
    expect(similarOpen(card("example", true), [card("near", true)])).toEqual([]);
  });
});

describe("similarNeedsRefill", () => {
  it("is false while the open cards fill the slider's count", () => {
    expect(similarNeedsRefill(50, SIMILAR_COUNT_DEFAULT, SIMILAR_FETCH_LIMIT)).toBe(false);
    expect(similarNeedsRefill(900, SIMILAR_COUNT_MAX, SIMILAR_FETCH_LIMIT)).toBe(false);
  });

  it("is true when they run short and the last search came back full", () => {
    expect(similarNeedsRefill(49, SIMILAR_COUNT_DEFAULT, SIMILAR_FETCH_LIMIT)).toBe(true);
  });

  it("is false when the last search came back short: there is no more", () => {
    expect(similarNeedsRefill(3, SIMILAR_COUNT_DEFAULT, 40)).toBe(false);
    expect(similarNeedsRefill(0, SIMILAR_COUNT_DEFAULT, 0)).toBe(false);
  });

  it("loads enough for a full slider and a pass of verdicts", () => {
    expect(SIMILAR_FETCH_LIMIT).toBeGreaterThanOrEqual(2 * SIMILAR_COUNT_MAX);
  });
});
