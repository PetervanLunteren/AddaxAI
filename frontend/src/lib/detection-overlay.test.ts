/**
 * Box labels must never ask for a named font.
 *
 * Every label pill used to name Arial (and Konva's own default is Arial).
 * On a Mac with a broken or duplicate Arial the browser still finds the
 * font, so it never falls back, and every label was drawn as boxed "?"
 * while the rest of the app looked fine (reported 2026-11-04). A render
 * test cannot see this: jsdom has no fonts, and the bug only shows on a
 * machine with a broken Arial. So the guard is on the source: the
 * overlay font lives in OVERLAY_FONT_FAMILY, and nothing names Arial.
 */

import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import type { DetectionResponse } from "../api/types";
import {
  computePillLayout,
  FONT,
  LINE_GAP,
  lineY,
  OVERLAY_FONT_FAMILY,
  PILL_PAD_Y,
} from "./detection-overlay";

const sources = import.meta.glob<string>("/src/**/*.{ts,tsx}", {
  query: "?raw",
  import: "default",
  eager: true,
});

describe("overlay font", () => {
  it("is the system UI font, not a named one", () => {
    expect(OVERLAY_FONT_FAMILY.split(",")[0].trim()).toBe("system-ui");
    expect(OVERLAY_FONT_FAMILY).not.toMatch(/arial/i);
  });

  it("is named nowhere else in the source", () => {
    const self = "/src/lib/detection-overlay.test.ts";
    const offenders = Object.entries(sources)
      .filter(([path, text]) => path !== self && /\barial\b/i.test(text))
      .map(([path]) => path);
    expect(Object.keys(sources).length).toBeGreaterThan(50);
    expect(offenders).toEqual([]);
  });
});

describe("label pill", () => {
  // No canvas in the test environment: measure 6 px per character.
  beforeAll(() => {
    vi.stubGlobal("document", {
      createElement: () => ({
        getContext: () => ({ font: "", measureText: (t: string) => ({ width: t.length * 6 }) }),
      }),
    });
  });
  afterAll(() => vi.unstubAllGlobals());

  const box = (over: Partial<DetectionResponse> = {}): DetectionResponse => ({
    id: "d",
    file_id: "f",
    category: "animal",
    confidence: 0.93,
    job_id: "job",
    bbox_x: 0.1,
    bbox_y: 0.1,
    bbox_width: 0.2,
    bbox_height: 0.2,
    label: null,
    label_confidence: null,
    common_name: null,
    scientific_name: null,
    label_taxonomy_id: null,
    classification_method: null,
    frame_number: null,
    verified: false,
    verified_at_utc: null,
    track_id: null,
    distance_m: null,
    ...over,
  });
  const fox = { label: "red fox", common_name: "red fox", label_confidence: 0.8 };

  it("has one line for a bare box, as before", () => {
    const pill = computePillLayout(box());
    expect(pill.lines).toEqual(["Animal 93%"]);
    expect(pill.pillHeight).toBe(PILL_PAD_Y + FONT + PILL_PAD_Y);
  });

  it("has two lines with a species, as before", () => {
    const pill = computePillLayout(box(fox));
    expect(pill.lines).toEqual(["Animal 93%", "Red fox 80%"]);
    expect(pill.pillHeight).toBe(PILL_PAD_Y + FONT + LINE_GAP + FONT + PILL_PAD_Y);
  });

  it("adds the distance as the last line, one line taller", () => {
    const pill = computePillLayout(box({ ...fox, distance_m: 12.3 }));
    expect(pill.lines).toEqual(["Animal 93%", "Red fox 80%", "12 m"]);
    expect(pill.pillHeight).toBe(lineY(3) - LINE_GAP + PILL_PAD_Y);
    expect(computePillLayout(box({ distance_m: 25 })).lines).toEqual(["Animal 93%", "25+ m"]);
  });

  it("is as wide as its widest line", () => {
    const pill = computePillLayout(box({ ...fox, distance_m: 3 }));
    expect(pill.pillWidth).toBe(6 + "Red fox 80%".length * 6 + 6);
  });
});
