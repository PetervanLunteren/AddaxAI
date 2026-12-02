import { describe, expect, it } from "vitest";

import type { DistanceFileItem, DistanceFit, DistancePoint } from "../api/types";
import {
  dayJumps,
  formatBoxDistance,
  parseMetres,
  referenceWarnings,
  sameReference,
  worstPoint,
} from "./distance-reference";

function points(...metres: number[]): DistancePoint[] {
  return metres.map((distance_m, i) => ({
    file_id: "a",
    frame: null,
    x: 0.5,
    y: i / 10,
    distance_m,
  }));
}

function fit(expected: number, errors: number[] = [0.1, -0.2, 0.1]): DistanceFit {
  return {
    slope: 1,
    intercept: 0,
    points: errors.map((e) => ({ fitted_m: 5, left_out_error_m: e })),
    expected_error_m: expected,
  };
}

describe("referenceWarnings", () => {
  it("has nothing to say about five points from 2 to 15 m that fit", () => {
    expect(referenceWarnings(points(2, 5, 8, 12, 15), fit(0.6))).toEqual([]);
  });

  it("warns below five points", () => {
    const warnings = referenceWarnings(points(2, 8, 12), null);
    expect(warnings).toHaveLength(1);
    expect(warnings[0]).toMatch(/^3 points/);
  });

  it("warns when the points do not reach under 5 m and to 10 m", () => {
    expect(referenceWarnings(points(5, 6, 8, 12, 15), null)[0]).toMatch(/span/);
    expect(referenceWarnings(points(2, 3, 4, 6, 9.9), null)[0]).toMatch(/span/);
  });

  it("warns on an expected error above 2 m, whatever the points", () => {
    const warnings = referenceWarnings(points(2, 5, 8, 12, 15), fit(2.4));
    expect(warnings).toEqual([expect.stringMatching(/expected error is 2\.4 m/)]);
    expect(referenceWarnings(points(2, 5, 8, 12, 15), fit(2))).toEqual([]);
  });

  it("leaves fewer than three points to the Check button", () => {
    expect(referenceWarnings(points(2, 12), null)).toEqual([]);
  });
});

describe("worstPoint", () => {
  it("is the largest error either way", () => {
    expect(worstPoint(fit(1, [0.5, -1.5, 1.0]))).toBe(1);
  });

  it("is null without a fit", () => {
    expect(worstPoint(null)).toBeNull();
  });
});

describe("sameReference", () => {
  const reference = { file_id: "a", frame: null };

  it("holds for the same points", () => {
    expect(
      sameReference(
        { reference, points: points(2, 8, 12) },
        { reference: { ...reference }, points: points(2, 8, 12) },
      ),
    ).toBe(true);
  });

  it("breaks on a changed distance, a moved point or another reference frame", () => {
    const before = { reference, points: points(2, 8, 12) };
    expect(sameReference(before, { reference, points: points(2, 8, 13) })).toBe(false);
    const moved = points(2, 8, 12);
    moved[0] = { ...moved[0], x: 0.6 };
    expect(sameReference(before, { reference, points: moved })).toBe(false);
    expect(
      sameReference(before, { reference: { file_id: "b", frame: null }, points: points(2, 8, 12) }),
    ).toBe(false);
  });
});

describe("parseMetres", () => {
  it("reads a decimal point or comma", () => {
    expect(parseMetres("4.5")).toBe(4.5);
    expect(parseMetres(" 4,5 ")).toBe(4.5);
  });

  it("refuses what the method cannot use", () => {
    expect(parseMetres("")).toBeNull();
    expect(parseMetres("abc")).toBeNull();
    expect(parseMetres("0.5")).toBeNull();
    expect(parseMetres("30")).toBeNull();
  });
});

describe("formatBoxDistance", () => {
  it("shows whole metres, half a metre rounding up", () => {
    expect(formatBoxDistance(1.4)).toBe("1 m");
    expect(formatBoxDistance(12.5)).toBe("13 m");
    expect(formatBoxDistance(24.9)).toBe("25 m");
  });

  it("shows the far limit as that limit or more", () => {
    expect(formatBoxDistance(25)).toBe("25+ m");
  });
});

describe("dayJumps", () => {
  const file = (id: string, at: string | null): DistanceFileItem => ({
    id,
    file_type: "image",
    captured_at_local: at,
  });

  it("goes to the first file and to the first file of the last day", () => {
    const files = [
      file("a", "2024-05-01T08:00:00"),
      file("b", "2024-05-02T09:00:00"),
      file("c", "2024-05-09T10:00:00"),
      file("d", "2024-05-09T16:00:00"),
      file("e", null),
    ];
    expect(dayJumps(files)).toEqual({ first: 0, last: 2 });
  });

  it("stays at the start without capture times", () => {
    expect(dayJumps([file("a", null)])).toEqual({ first: 0, last: 0 });
  });
});
