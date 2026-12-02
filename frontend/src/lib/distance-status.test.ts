import { describe, expect, it } from "vitest";

import { distanceStatusLabel, needsDistanceRun } from "./distance-status";

describe("distanceStatusLabel", () => {
  it("shows nothing without reference points", () => {
    expect(distanceStatusLabel({ status: "none", missing_files: 0 })).toBeNull();
  });

  it("names the status", () => {
    expect(distanceStatusLabel({ status: "points_set", missing_files: 40 })).toBe("Points set");
    expect(distanceStatusLabel({ status: "up_to_date", missing_files: 0 })).toBe("Up to date");
  });

  it("counts the files left when out of date", () => {
    expect(distanceStatusLabel({ status: "out_of_date", missing_files: 1 })).toBe(
      "Out of date, 1 file",
    );
    expect(distanceStatusLabel({ status: "out_of_date", missing_files: 12 })).toBe(
      "Out of date, 12 files",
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
