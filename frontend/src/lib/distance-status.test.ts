import { describe, expect, it } from "vitest";

import { distanceStatusLabel, needsDistanceRun, runnableIds } from "./distance-status";

describe("distanceStatusLabel", () => {
  it("says so without reference points", () => {
    expect(distanceStatusLabel({ status: "none", missing_files: 0 })).toBe("Not set");
  });

  it("names the status, without counting files", () => {
    expect(distanceStatusLabel({ status: "to_estimate", missing_files: 40 })).toBe(
      "Ready to estimate",
    );
    expect(distanceStatusLabel({ status: "to_estimate", missing_files: 1 })).toBe(
      "Ready to estimate",
    );
    expect(distanceStatusLabel({ status: "estimated", missing_files: 0 })).toBe("Estimated");
  });
});

describe("needsDistanceRun", () => {
  it("is true while files are left", () => {
    expect(needsDistanceRun({ status: "to_estimate", missing_files: 3 })).toBe(true);
    expect(needsDistanceRun({ status: "estimated", missing_files: 0 })).toBe(false);
    expect(needsDistanceRun({ status: "none", missing_files: 0 })).toBe(false);
  });
});

describe("runnableIds", () => {
  const rows = [
    { id: "a", distance: { status: "to_estimate" as const, missing_files: 3 } },
    { id: "b", distance: { status: "estimated" as const, missing_files: 0 } },
    { id: "c", distance: { status: "none" as const, missing_files: 0 } },
    { id: "d", distance: { status: "to_estimate" as const, missing_files: 1 } },
  ];

  it("takes the selected deployments with work and skips the rest", () => {
    expect(runnableIds(rows, new Set(["a", "b", "c"]))).toEqual(["a"]);
    expect(runnableIds(rows, new Set(["b", "c"]))).toEqual([]);
  });

  it("keeps the order of the rows, and leaves what is not selected", () => {
    expect(runnableIds(rows, new Set(["d", "a"]))).toEqual(["a", "d"]);
  });

  it("drops a selected deployment that no longer exists", () => {
    expect(runnableIds(rows, new Set(["a", "gone"]))).toEqual(["a"]);
  });
});
