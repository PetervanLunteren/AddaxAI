import { describe, expect, it } from "vitest";

import type { DistanceFileItem, DistanceFit, DistancePoint } from "../api/types";
import {
  browsable,
  checkProgressText,
  formatBoxDistance,
  mainWarning,
  nextForReference,
  parseMetres,
  referenceWarnings,
  sameReference,
  spreadOverTime,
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

const file = (id: string, empty: boolean, midday = true): DistanceFileItem => ({
  id,
  file_type: "image",
  captured_at_local: null,
  empty,
  midday,
});

describe("browsable", () => {
  const files = [file("a", true), file("b", false), file("c", false), file("d", true)];

  it("is every picture without the switch", () => {
    expect(browsable(files, false, "b")).toEqual(files);
  });

  it("keeps the empty pictures and the reference image itself", () => {
    expect(browsable(files, true, "b").map((f) => f.id)).toEqual(["a", "b", "d"]);
  });

  it("leaves out an empty picture that is not from around midday", () => {
    const night = [...files, file("e", true, false)];
    expect(browsable(night, true, "b").map((f) => f.id)).toEqual(["a", "b", "d"]);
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

describe("spreadOverTime", () => {
  const at = (id: string, time: string | null): DistanceFileItem => ({
    id,
    file_type: "image",
    captured_at_local: time,
    empty: false,
    midday: false,
  });
  const ids = (files: DistanceFileItem[]) => files.map((f) => f.id);

  it("shows every picture of a small deployment", () => {
    const files = [at("a", "2024-05-01T08:00:00"), at("b", "2024-05-02T08:00:00")];
    expect(spreadOverTime(files, 16)).toEqual(files);
  });

  it("spreads over time, so a busy day does not fill the sheet", () => {
    // Ten pictures in the first minutes, then one a day for four days.
    const burst = Array.from({ length: 10 }, (_, i) =>
      at(`burst${i}`, `2024-05-01T08:0${i}:00`),
    );
    const days = [2, 3, 4, 5].map((d) => at(`day${d}`, `2024-05-0${d}T08:00:00`));
    expect(ids(spreadOverTime([...burst, ...days], 5))).toEqual([
      "burst0",
      "day2",
      "day3",
      "day4",
      "day5",
    ]);
  });

  it("fills the sheet from the rest where the capture times cluster", () => {
    // Two bursts of four: the moments only reach the ends of each.
    const files = [1, 9].flatMap((day) =>
      [0, 1, 2, 3].map((sec) => at(`d${day}s${sec}`, `2024-05-0${day}T08:00:0${sec}`)),
    );
    const sheet = spreadOverTime(files, 6);
    expect(sheet).toHaveLength(6);
    expect(new Set(sheet).size).toBe(6);
    // Oldest first, and both ends of the deployment are in.
    expect(ids(sheet)).toEqual(ids(files.filter((f) => sheet.includes(f))));
    expect(ids(sheet)).toEqual(expect.arrayContaining(["d1s0", "d9s3"]));
  });

  it("spreads over the list when no picture has a capture time", () => {
    const files = Array.from({ length: 9 }, (_, i) => at(`f${i}`, null));
    expect(ids(spreadOverTime(files, 3))).toEqual(["f0", "f4", "f8"]);
  });
});

describe("mainWarning", () => {
  it("is the most serious weakness, or nothing for a good reference", () => {
    const fit = (error: number): DistanceFit => ({
      slope: 1,
      intercept: 0,
      points: [],
      expected_error_m: error,
    });
    // Three points close together, and a poor fit: the fit is what matters.
    expect(mainWarning(points(2, 3, 4), fit(3))).toContain("expected error");
    expect(mainWarning(points(2, 3, 4), fit(0.5))).toContain("span");
    expect(mainWarning(points(2, 4, 6, 8, 12), fit(0.5))).toBeNull();
  });
});
