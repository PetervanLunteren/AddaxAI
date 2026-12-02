import { describe, expect, it } from "vitest";

import { distanceStatusLabel, needsDistanceRun } from "./distance-status";

describe("distanceStatusLabel", () => {
  it("shows nothing without reference points", () => {
    expect(distanceStatusLabel({ status: "none", missing_files: 0 })).toBeNull();
  });

  it("names the status", () => {
    expect(distanceStatusLabel({ status: "points_set", missing_files: 40 })).toBe(
      "Ready to estimate",
    );
    expect(distanceStatusLabel({ status: "up_to_date", missing_files: 0 })).toBe("Estimated");
  });

  it("counts the files left to estimate", () => {
    expect(distanceStatusLabel({ status: "out_of_date", missing_files: 1 })).toBe(
      "1 file to estimate",
    );
    expect(distanceStatusLabel({ status: "out_of_date", missing_files: 12 })).toBe(
      "12 files to estimate",
    );
  });
});

describe("needsDistanceRun", () => {
  it("is true while files are left", () => {
    expect(needsDistanceRun({ status: "points_set", missing_files: 3 })).toBe(true);
    expect(needsDistanceRun({ status: "up_to_date", missing_files: 0 })).toBe(false);
    expect(needsDistanceRun({ status: "none", missing_files: 0 })).toBe(false);
  });
});
