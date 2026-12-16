/**
 * Shared constants and helpers for detection bbox / label rendering.
 *
 * Used by both AnnotationCanvas (Konva) and VideoPlayer (SVG) so that
 * visual styling stays consistent across both views.
 */

import { formatConfidencePct } from "./confidence";
import { className } from "./class-name";
import { getDetectionColor } from "./detection-utils";
import { formatBoxDistance } from "./distance-reference";
import { resolveSpeciesName } from "./species-name-mode";
import { capitalize } from "./utils";
import type { DetectionResponse } from "../api/types";

// ── Layout constants ──────────────────────────────────────────────
export const PILL_PAD_X = 6;
export const PILL_PAD_Y = 4;
export const LINE_GAP = 2;
export const FONT = 12; // both pill lines share one size
/**
 * The one font every box label is measured and drawn with: the system
 * UI font, the same one the rest of the app shows. Never a named font:
 * a Mac with a broken copy of one still "has" it, so the browser never
 * falls back and draws every glyph as a boxed "?" (reported 2026-11-04),
 * and Linux may not have it at all. Konva's own default is such a named
 * font, so every Konva Text here must pass this. Pinned by
 * `detection-overlay.test.ts`.
 */
export const OVERLAY_FONT_FAMILY =
  // eslint-disable-next-line no-restricted-syntax -- font names
  'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
export const TEXT_START_X = PILL_PAD_X; // no dot, text starts at the pad

export const BBOX_STROKE_WIDTH = 2;
export const BBOX_OPACITY = 0.5;
export const BBOX_CORNER_RADIUS = 4;
export const DIM_FILL = "rgba(0, 0, 0, 0.35)";
/** The one selection rule, for every surface that draws boxes: with a
 *  box selected, it is drawn as it is and every other box fades to this
 *  factor, label pill included, so the one a person is acting on stands
 *  out in a frame of thirty. Not hidden: the labels of the others are
 *  what a person reads to decide which box to select next. Resize
 *  handles belong to the selected box alone. The player had this rule
 *  and the still did not (2026-11-03). */
export const OTHER_BOX_DIM = 0.25;
export const PILL_BG = "rgba(0,0,0,0.5)";

// ── Text measurement ──────────────────────────────────────────────
let _measureCtx: CanvasRenderingContext2D | null = null;

export function measureTextWidth(
  text: string,
  fontSize: number,
  bold: boolean,
): number {
  if (!_measureCtx) {
    _measureCtx = document.createElement("canvas").getContext("2d")!;
  }
  _measureCtx.font = `${bold ? "bold " : ""}${fontSize}px ${OVERLAY_FONT_FAMILY}`;
  return _measureCtx.measureText(text).width;
}

// ── Canvas rounded-rect sub-path (for Konva evenodd overlays) ─────
export function roundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  r = Math.min(r, w / 2, h / 2);
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

// ── SVG rounded-rect sub-path (for SVG evenodd overlays) ──────────
export function svgRoundedRectPath(
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): string {
  r = Math.min(r, w / 2, h / 2);
  return (
    `M${x + r},${y}` +
    `h${w - 2 * r}` +
    `a${r},${r},0,0,1,${r},${r}` +
    `v${h - 2 * r}` +
    `a${r},${r},0,0,1,${-r},${r}` +
    `h${-(w - 2 * r)}` +
    `a${r},${r},0,0,1,${-r},${-r}` +
    `v${-(h - 2 * r)}` +
    `a${r},${r},0,0,1,${r},${-r}Z`
  );
}

// ── Pill layout computation ───────────────────────────────────────
export interface PillLayout {
  /** The text of the label, one entry per line: the category, then the
   *  species when the box has one, then the distance when it has one.
   *  Renderers draw each line at `lineY(i)` and decide nothing else. */
  lines: string[];
  pillWidth: number;
  pillHeight: number;
  color: string;
}

/** The y of line `i` of a pill, in pill units, from the pill's top. */
export function lineY(i: number): number {
  return PILL_PAD_Y + i * (FONT + LINE_GAP);
}

export function computePillLayout(detection: DetectionResponse): PillLayout {
  const lines = [`${className(detection.category)} ${formatConfidencePct(detection.confidence)}`];
  if (detection.label) {
    const name = resolveSpeciesName(detection) || detection.label;
    lines.push(
      `${capitalize(name)} ${formatConfidencePct(detection.label_confidence ?? detection.confidence)}`,
    );
  }
  if (detection.distance_m != null) lines.push(formatBoxDistance(detection.distance_m));

  const widest = Math.max(...lines.map((text) => measureTextWidth(text, FONT, false)));
  return {
    lines,
    pillWidth: TEXT_START_X + widest + PILL_PAD_X,
    pillHeight: lineY(lines.length) - LINE_GAP + PILL_PAD_Y,
    color: getDetectionColor(detection),
  };
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Where a box's label pill goes. Above the box when there is room, else
 * below it, else inside at the top (a box spanning the full height, the
 * only case with nowhere else). Clamped to the frame horizontally so a
 * box at the right edge keeps its label on the picture.
 *
 * One rule for every renderer (Konva canvas, SVG, 2D canvas). Each used
 * to carry its own copy that fell back to *inside* the box, which put
 * the pill on the animal's head whenever the box touched the top edge
 * (Grant Hiebert, 2026-08-25). `box`, `pill` and `frame` share one unit:
 * pass the pill size already scaled to it.
 */
export function placePill(
  box: Rect,
  pill: { width: number; height: number },
  frame: { width: number; height: number },
): { x: number; y: number } {
  const x = Math.max(0, Math.min(box.x, frame.width - pill.width));
  let y: number;
  if (box.y - pill.height >= 0) {
    y = box.y - pill.height;
  } else if (box.y + box.height + pill.height <= frame.height) {
    y = box.y + box.height;
  } else {
    y = box.y;
  }
  return { x, y };
}
