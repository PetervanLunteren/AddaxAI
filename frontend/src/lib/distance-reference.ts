/**
 * The rules of a distance reference that the dialog shows, kept apart
 * from the dialog so they can be tested.
 *
 * The backend refuses fewer than MIN_POINTS points and distances outside
 * MIN_M to MAX_M (backend/app/api/schemas/distance.py). Everything else
 * here is advice: the user can save a weak reference, but is told.
 */

import { t } from "i18next";
import type {
  DistanceFileItem,
  DistancePicture,
  DistanceReferenceInput,
} from "../api/types";
import { formatDecimals } from "./numbers";

/** The fewest points that can be checked and saved. */
export const MIN_POINTS = 3;
/** The range the method works in (`MIN_M`, `MAX_M` in distance.py). */
export const MIN_M = 1;
export const MAX_M = 25;
/** What the TRAPPER docs advise: 5 to 8 distances, such as 2, 5, 10, 15 and
 *  20 m (section 3 of future-plans/depth-estimation.md). No study tests how
 *  many are enough, so this is advice in the "Tips" card, not a warning. */
export const PRACTICE_MIN_POINTS = 5;
export const PRACTICE_MAX_POINTS = 8;
export const PRACTICE_NEAR_M = 2;
export const PRACTICE_FAR_M = 20;

/** What makes a good set of points, shown next to the points before the
 *  first click. Afterwards step 4 shows how good they are: the average
 *  error and the error per point, without a warning, because how large an
 *  error a study can live with is the user's call (dropped 2026-12-04).
 *
 *  A point reads a patch of 3 by 3 cells of the depth picture
 *  (`patch_value` in distance.py), where the papers read a mask or a box
 *  over the whole reference object. So the click has to land well inside
 *  something solid. */
export const POINT_ADVICE = [
  t("distance.advice.number", "At least {{min}} points, but more is better. Aim for {{from}} to {{to}}.", {
    min: MIN_POINTS,
    from: PRACTICE_MIN_POINTS,
    to: PRACTICE_MAX_POINTS,
  }),
  t(
    "distance.advice.spread",
    "Spread them from about {{near}} m to {{far}} m, as far as the view goes. Distances beyond the farthest point are guessed.",
    { near: PRACTICE_NEAR_M, far: PRACTICE_FAR_M },
  ),
  t(
    "distance.advice.where",
    "Click the middle of the person, the sign or another solid object, not thin poles or bushes. Scroll to zoom in.",
  ),
];

/** An error stands out in the table when it is past both of these: more
 *  than a metre, and more than this share of the point's own distance. Two
 *  metres off at 18 m is this method on a far point; two metres off at 3 m
 *  is a mistyped or misplaced point. A judgment, not a figure from the
 *  papers. */
export const LARGE_ERROR_M = 1;
export const LARGE_ERROR_SHARE = 0.3;

/** Whether a point's error is large enough to look at the point again. */
export function isLargeError(distanceM: number, errorM: number): boolean {
  const size = Math.abs(errorM);
  return size > LARGE_ERROR_M && size > LARGE_ERROR_SHARE * distanceM;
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

/** The steps of the reference dialog, in order, each with the heading
 *  and the caption the dialog shows for it: one sentence, two short ones
 *  at most, because people scan a dialog. What does not fit belongs in
 *  the docs. */
export const REFERENCE_STEPS = [
  {
    id: "camera",
    label: t("distance.step.camera", "Camera"),
    heading: t("distance.step.cameraHeading", "Make sure this deployment is one camera at one position"),
    text: t("distance.step.cameraText", "If the view changes between these pictures, split the deployment first and come back for each part."),
  },
  {
    id: "reference",
    label: t("distance.step.reference", "Reference image"),
    heading: t("distance.step.referenceHeading", "Choose the reference image"),
    text: t("distance.step.referenceText", "Pick a daylight picture with a clear view of the ground: no animals, fog or strong shadows."),
  },
  {
    id: "points",
    label: t("distance.step.points", "Points"),
    heading: t("distance.step.pointsHeading", "Mark the reference points"),
    text: t("distance.step.pointsText", "Click the picture where you know the distance and type the metres, on as many pictures as you need."),
  },
  {
    id: "check",
    label: t("distance.step.check", "Check and save"),
    heading: t("distance.step.checkHeading", "Check the fit and save"),
    text: t("distance.step.checkText", "Check the depth map and the error table, and save if all looks good. A large error can indicate a mistyped or misplaced point."),
  },
] as const;
export type ReferenceStep = (typeof REFERENCE_STEPS)[number]["id"];

/** How many pictures step 1 shows of the deployment. */
export const OVERVIEW_PICTURES = 16;

/** `count` items spread evenly over a list, its first and last included. */
function spreadOverList<T>(items: T[], count: number): T[] {
  if (items.length <= count) return items;
  if (count === 1) return [items[0]];
  const step = (items.length - 1) / (count - 1);
  return Array.from({ length: count }, (_, k) => items[Math.round(k * step)]);
}

/**
 * `count` pictures spread over the deployment, oldest first (all of them
 * when there are no more).
 *
 * First the picture closest to each of `count` moments from the first
 * capture to the last: over time, not over the list, so a day with 500
 * pictures does not fill the sheet. Where pictures cluster, several
 * moments land on the same one, and the free places are filled from the
 * rest of the list, spread evenly. `files` is in time order with the
 * undated ones last.
 */
export function spreadOverTime(files: DistanceFileItem[], count: number): DistanceFileItem[] {
  if (files.length <= count) return files;
  const picked = new Set<DistanceFileItem>();
  const dated = files.filter((f) => f.captured_at_local !== null);
  if (dated.length >= 2) {
    const times = dated.map((f) => Date.parse(f.captured_at_local!));
    const span = times[times.length - 1] - times[0];
    let from = 0;
    for (let k = 0; k < count; k++) {
      const moment = times[0] + (span * k) / (count - 1);
      // The list is in time order, so the closest picture is never before
      // the one the last moment took.
      while (
        from < times.length - 1 &&
        Math.abs(times[from + 1] - moment) <= Math.abs(times[from] - moment)
      ) {
        from++;
      }
      picked.add(dated[from]);
    }
  }
  const rest = files.filter((f) => !picked.has(f));
  for (const f of spreadOverList(rest, count - picked.size)) picked.add(f);
  return files.filter((f) => picked.has(f));
}

/** A picture that looks like a reference image: empty, and taken around
 *  midday, the nearest the app has to "in daylight". */
export function isCandidate(file: DistanceFileItem): boolean {
  return file.empty && file.midday;
}

/** The pictures to browse: all of them, or with `onlyCandidates` those
 *  that look like a reference image, and the reference image itself, so
 *  it never drops out of view. */
export function browsable(
  files: DistanceFileItem[],
  onlyCandidates: boolean,
  referenceFileId: string | undefined,
): DistanceFileItem[] {
  return onlyCandidates
    ? files.filter((f) => isCandidate(f) || f.id === referenceFileId)
    : files;
}

/** What a running Check is doing, from its progress: `done` pictures of
 *  `total`, both 0 while the model loads. */
export function checkProgressText(progress: { done: number; total: number } | null): string {
  if (!progress || progress.total === 0) return t("distance.check.loading", "Loading the depth model...");
  if (progress.done >= progress.total) return t("distance.check.drawing", "Drawing the distance lines...");
  return t("distance.check.picture", "Checking picture {{number}} of {{total}}...", {
    number: progress.done + 1,
    total: progress.total,
  });
}

/** The deployment "Save and next deployment" goes to: the next row of the
 *  table that can have reference points, or null on the last one. A paired
 *  deployment is two cameras and cannot. */
export function nextForReference(
  rows: { id: string; paired_cameras: boolean }[],
  currentId: string,
): string | null {
  const from = rows.findIndex((r) => r.id === currentId);
  if (from === -1) return null;
  return rows.slice(from + 1).find((r) => !r.paired_cameras)?.id ?? null;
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
  return `${formatDecimals(value, 1)} m`;
}

/** A box's stored distance as its label shows it: whole metres, "12 m",
 *  and "25+ m" at the far limit, which the app stores as `MAX_M` to mean
 *  "25 m or more". The annotated copies draw the same text through
 *  `format_box_distance` in `backend/app/ml/inference/distance.py`. */
export function formatBoxDistance(distanceM: number): string {
  // eslint-disable-next-line i18next/no-literal-string -- a number and its unit
  return distanceM >= MAX_M ? `${MAX_M}+ m` : `${Math.round(distanceM)} m`;
}
