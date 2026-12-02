import { describe, expect, it } from "vitest";

import type { DistanceFileItem, DistanceFit, DistancePoint } from "../api/types";
import {
  browsable,
  checkProgressText,
  formatBoxDistance,
  nextForReference,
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

const file = (id: string, empty: boolean): DistanceFileItem => ({
  id,
  file_type: "image",
  captured_at_local: null,
  empty,
});

describe("browsable", () => {
  const files = [file("a", true), file("b", false), file("c", false), file("d", true)];

  it("is every picture without the switch", () => {
    expect(browsable(files, false, "b")).toEqual(files);
  });

  it("keeps the empty pictures and the reference image itself", () => {
    expect(browsable(files, true, "b").map((f) => f.id)).toEqual(["a", "b", "d"]);
  });
});

describe("checkProgressText", () => {
  it("says the model is loading until the pictures are counted", () => {
    expect(checkProgressText(null)).toBe("Loading the depth model...");
    expect(checkProgressText({ done: 0, total: 0 })).toBe("Loading the depth model...");
  });

  it("names the picture being checked, not the last one done", () => {
    expect(checkProgressText({ done: 0, total: 11 })).toBe("Checking picture 1 of 11...");
    expect(checkProgressText({ done: 10, total: 11 })).toBe("Checking picture 11 of 11...");
  });

  it("says what is left after the last picture", () => {
    expect(checkProgressText({ done: 11, total: 11 })).toBe("Drawing the distance lines...");
  });
});

describe("nextForReference", () => {
  const rows = [
    { id: "a", paired_cameras: false },
    { id: "b", paired_cameras: true },
    { id: "c", paired_cameras: false },
  ];

  it("is the next row of the table", () => {
    expect(nextForReference([rows[0], rows[2]], "a")).toBe("c");
  });

  it("skips a paired deployment, which cannot have points", () => {
    expect(nextForReference(rows, "a")).toBe("c");
  });

  it("is nothing on the last row, or for a row the table does not show", () => {
    expect(nextForReference(rows, "c")).toBeNull();
    expect(nextForReference(rows, "zzz")).toBeNull();
  });
});
