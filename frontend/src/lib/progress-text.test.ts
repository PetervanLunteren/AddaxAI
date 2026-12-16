import { describe, expect, it } from "vitest";

import { progressText } from "./progress-text";

describe("progressText", () => {
  it("shows a raw line as it is", () => {
    expect(progressText("numpy-2.1.0 [64 MB]")).toBe("numpy-2.1.0 [64 MB]");
    expect(progressText("raw", null)).toBe("raw");
  });

  it("fills in the values of a line", () => {
    const step = { code: "reprocess.deployment", values: { number: 2, total: 5 } };
    expect(progressText("x", step)).toBe("Processing deployment 2/5...");
  });

  it("translates a line inside a line, and keeps a raw one", () => {
    const inner = { code: "download.start", values: {} };
    expect(
      progressText("x", { code: "step", values: { number: 1, total: 2, message: inner } }),
    ).toBe("Step 1/2 - Starting download...");
    expect(
      progressText("x", { code: "prepare.installing", values: { what: "numpy" } }),
    ).toBe("Installing: numpy");
  });

  it("falls back to the English of a code it does not know", () => {
    expect(progressText("Something new", { code: "new.code", values: {} })).toBe("Something new");
  });
});
