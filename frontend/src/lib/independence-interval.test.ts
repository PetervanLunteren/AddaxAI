import { describe, expect, it } from "vitest";

import { minutesToIntervalSeconds } from "./independence-interval";

describe("minutesToIntervalSeconds", () => {
  it("raises anything below two minutes to two minutes", () => {
    expect(minutesToIntervalSeconds("0.5")).toBe(120);
    expect(minutesToIntervalSeconds("1")).toBe(120);
    expect(minutesToIntervalSeconds("1.99")).toBe(120);
  });

  it("keeps two minutes and more, decimals included", () => {
    expect(minutesToIntervalSeconds("2")).toBe(120);
    expect(minutesToIntervalSeconds("2.5")).toBe(150);
    expect(minutesToIntervalSeconds("45")).toBe(2700);
  });

  it("reads zero, nothing and nonsense as disabled", () => {
    expect(minutesToIntervalSeconds("0")).toBe(0);
    expect(minutesToIntervalSeconds("")).toBe(0);
    expect(minutesToIntervalSeconds("-3")).toBe(0);
    expect(minutesToIntervalSeconds("abc")).toBe(0);
  });
});
