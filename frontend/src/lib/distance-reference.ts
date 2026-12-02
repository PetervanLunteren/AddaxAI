/**
 * The rules of a distance reference that the dialog shows, kept apart
 * from the dialog so they can be tested.
 *
 * The backend refuses fewer than MIN_POINTS points and distances outside
 * MIN_M to MAX_M (backend/app/api/schemas/distance.py). Everything else
 * here is advice: the user can save a weak reference, but is told.
 */

import type {
  DistanceFileItem,
  DistanceFit,
  DistancePicture,
  DistancePoint,
  DistanceReferenceInput,
} from "../api/types";

/** The fewest points that can be checked and saved. */
export const MIN_POINTS = 3;
/** Fewer points than this get a warning. */
export const ADVISED_POINTS = 5;
/** The points should reach below the first and to the second. */
export const NEAR_M = 5;
export const FAR_M = 10;
/** An expected error above this gets a warning. */
export const ERROR_WARNING_M = 2;
/** The range the method works in (`MIN_M`, `MAX_M` in distance.py). */
export const MIN_M = 1;
export const MAX_M = 25;

/** One line of advice per weakness, empty for a good reference. */
export function referenceWarnings(points: DistancePoint[], fit: DistanceFit | null): string[] {
  const warnings: string[] = [];
  if (points.length >= MIN_POINTS && points.length < ADVISED_POINTS) {
    warnings.push(
      `${points.length} points. ${ADVISED_POINTS} or more make a stronger reference.`,
    );
  }
  const distances = points.map((p) => p.distance_m);
  if (
    points.length >= MIN_POINTS &&
    !(Math.min(...distances) < NEAR_M && Math.max(...distances) >= FAR_M)
  ) {
    warnings.push(
      `The points should span from under ${NEAR_M} m to ${FAR_M} m or more, ` +
        "or distances outside them are guessed.",
    );
  }
  if (fit && fit.expected_error_m > ERROR_WARNING_M) {
    warnings.push(
      `The expected error is ${formatMetres(fit.expected_error_m)}. ` +
        "Check the typed distances, and move points that sit on trunks or bushes " +
        "to the ground.",
    );
  }
  return warnings;
}

/** The point the fit gets most wrong, or null without a fit. */
export function worstPoint(fit: DistanceFit | null): number | null {
  if (!fit || fit.points.length === 0) return null;
  let worst = 0;
  fit.points.forEach((p, i) => {
    if (Math.abs(p.left_out_error_m) > Math.abs(fit.points[worst].left_out_error_m)) {
      worst = i;
    }
  });
  return worst;
}

/** Whether two sets of points and reference frames are the same, so a
 *  Check of one still holds for the other. */
export function sameReference(a: DistanceReferenceInput, b: DistanceReferenceInput): boolean {
  return JSON.stringify(normalise(a)) === JSON.stringify(normalise(b));
}

function normalise(r: DistanceReferenceInput) {
  const picture = (p: DistancePicture) => [p.file_id, p.frame ?? null];
  return [
    picture(r.reference),
    r.points.map((p) => [...picture(p), p.x, p.y, p.distance_m]),
  ];
}

/** Whether a point or a reference frame is on the picture on screen. */
export function onPicture(p: DistancePicture, shown: DistancePicture): boolean {
  return p.file_id === shown.file_id && (p.frame ?? null) === (shown.frame ?? null);
}

/** Metres typed by the user, or null when it is not a distance the
 *  method can use. Accepts a decimal comma. */
export function parseMetres(text: string): number | null {
  const value = Number(text.trim().replace(",", "."));
  if (text.trim() === "" || !Number.isFinite(value)) return null;
  return value >= MIN_M && value <= MAX_M ? value : null;
}

/** "1.2 m": one decimal, the precision a reference is good for. */
export function formatMetres(value: number): string {
  return `${value.toFixed(1)} m`;
}

/** A box's stored distance as its label shows it: whole metres, "12 m",
 *  and "25+ m" at the far limit, which the app stores as `MAX_M` to mean
 *  "25 m or more". The annotated copies draw the same text through
 *  `format_box_distance` in `backend/app/ml/inference/distance.py`. */
export function formatBoxDistance(distanceM: number): string {
  return distanceM >= MAX_M ? `${MAX_M}+ m` : `${Math.round(distanceM)} m`;
}

/** Where First day and Last day jump to in the list: the first file, and
 *  the first file of the last day that has a capture time. */
export function dayJumps(files: DistanceFileItem[]): { first: number; last: number } {
  const dated = files.filter((f) => f.captured_at_local !== null);
  if (dated.length === 0) return { first: 0, last: 0 };
  const lastDay = dated[dated.length - 1].captured_at_local!.slice(0, 10);
  return {
    first: 0,
    last: files.findIndex((f) => f.captured_at_local?.slice(0, 10) === lastDay),
  };
}
