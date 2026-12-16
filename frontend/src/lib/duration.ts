/**
 * Human-friendly duration formatting for progress displays.
 *
 * tqdm reports elapsed / remaining as "MM:SS" (or "H:MM:SS") strings,
 * which read like a stopwatch and churn every second. For long runs a
 * rounded, worded value ("about 35 min") is calmer and more honest
 * about how precise the estimate really is.
 */

import { t } from "i18next";
import { formatDecimals } from "./numbers";

/** Parse a tqdm time string ("MM:SS" / "H:MM:SS") into seconds, or
 * null if it doesn't look like one. */
function tqdmTimeToSeconds(raw: string): number | null {
  const parts = raw.trim().split(":");
  if (parts.length < 2 || parts.length > 3) return null;
  const nums = parts.map((p) => Number(p));
  if (nums.some((n) => Number.isNaN(n))) return null;
  return parts.length === 2
    ? nums[0] * 60 + nums[1]
    : nums[0] * 3600 + nums[1] * 60 + nums[2];
}

/** Worded duration. Under a minute shows the real seconds ("45 sec");
 * above, whole minutes / hours ("13 min", "1 h 10 min"). Floors so it
 * never overstates. Used for the exact elapsed time and, after
 * bucketing, the remaining estimate. */
export function humanizeDuration(seconds: number): string {
  if (seconds < 60) return t("duration.seconds", "{{seconds}} sec", { seconds: Math.floor(seconds) });
  const mins = Math.floor(seconds / 60);
  if (mins < 60) return t("duration.minutes", "{{minutes}} min", { minutes: mins });
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return m === 0
    ? t("duration.hours", "{{hours}} h", { hours: h })
    : t("duration.hoursMinutes", "{{hours}} h {{minutes}} min", { hours: h, minutes: m });
}

/** Snap an estimate (>= 1 min) to a stable bucket so a jittery ETA stops
 * flickering. Buckets grow with the value (nearest 1 min under 10 min,
 * 5 min under an hour, 15 min under 3 h, 30 min under 5 h, 1 h beyond):
 * precision should match how rough the guess is, and a big ETA only
 * needs to be roughly right. The displayed value then holds while the
 * true estimate wobbles within its bucket. */
function bucketEstimate(seconds: number): number {
  const mins = seconds / 60;
  const step =
    mins < 10
      ? 1
      : mins < 60
        ? 5
        : mins < 180
          ? 15
          : mins < 300
            ? 30
            : 60;
  return Math.round(mins / step) * step * 60;
}

/** The progress lines that name what is being processed. `unit` is the
 * worker's own word ("video", "crop"), sometimes with an "s". */
export function unitTexts(unit: string): {
  processing: string;
  perSecond: string;
  timePer: string;
} {
  switch (unit.replace(/s$/, "")) {
    case "animal":
      return {
        processing: t("progressUnit.animal.processing", "Processing animal:"),
        perSecond: t("progressUnit.animal.perSecond", "Animal per second"),
        timePer: t("progressUnit.animal.timePer", "Time per animal"),
      };
    case "crop":
      return {
        processing: t("progressUnit.crop.processing", "Processing crop:"),
        perSecond: t("progressUnit.crop.perSecond", "Crop per second"),
        timePer: t("progressUnit.crop.timePer", "Time per crop"),
      };
    case "deployment":
      return {
        processing: t("progressUnit.deployment.processing", "Processing deployment:"),
        perSecond: t("progressUnit.deployment.perSecond", "Deployment per second"),
        timePer: t("progressUnit.deployment.timePer", "Time per deployment"),
      };
    case "file":
      return {
        processing: t("progressUnit.file.processing", "Processing file:"),
        perSecond: t("progressUnit.file.perSecond", "File per second"),
        timePer: t("progressUnit.file.timePer", "Time per file"),
      };
    case "frame":
      return {
        processing: t("progressUnit.frame.processing", "Processing frame:"),
        perSecond: t("progressUnit.frame.perSecond", "Frame per second"),
        timePer: t("progressUnit.frame.timePer", "Time per frame"),
      };
    case "image":
      return {
        processing: t("progressUnit.image.processing", "Processing image:"),
        perSecond: t("progressUnit.image.perSecond", "Image per second"),
        timePer: t("progressUnit.image.timePer", "Time per image"),
      };
    case "picture":
      return {
        processing: t("progressUnit.picture.processing", "Processing picture:"),
        perSecond: t("progressUnit.picture.perSecond", "Picture per second"),
        timePer: t("progressUnit.picture.timePer", "Time per picture"),
      };
    case "video":
      return {
        processing: t("progressUnit.video.processing", "Processing video:"),
        perSecond: t("progressUnit.video.perSecond", "Video per second"),
        timePer: t("progressUnit.video.timePer", "Time per video"),
      };
    default:
      return {
        processing: t("progressUnit.item.processing", "Processing items:"),
        perSecond: t("progressUnit.item.perSecond", "Items per second"),
        timePer: t("progressUnit.item.timePer", "Time per item"),
      };
  }
}

/** Format a processing speed for the progress info card.
 *
 * The backend normalises tqdm speeds to items per second, so slow work
 * (a minute per video) arrives as 0.0166 and would render as "0.0",
 * which reads as stalled. Below 1/s the display flips to the inverse,
 * like tqdm's own "s/it" mode: "Time per video: 34 sec". Above 1/s the
 * familiar "Videos per second: 2.3" stays. */
export function formatRate(
  rate: number,
  unit: string,
): { label: string; value: string } {
  const texts = unitTexts(unit);
  if (rate >= 1) return { label: texts.perSecond, value: formatDecimals(rate, 1) };
  const secondsPer = 1 / rate;
  const value =
    secondsPer < 10
      ? t("duration.seconds", "{{seconds}} sec", { seconds: formatDecimals(secondsPer, 1) })
      : humanizeDuration(secondsPer);
  return { label: texts.timePer, value };
}

/** One-word form of {@link formatRate}, for the collapsed summary line
 * where there is no room for "Animals per second".
 *
 * Delegates rather than re-deriving, so the two can never disagree
 * about which way round to express a given speed: "11.1/sec" above one
 * per second, "34 sec each" below it. */
export function formatRateShort(rate: number, unit: string): string {
  const { value } = formatRate(rate, unit);
  return rate >= 1
    ? t("duration.perSecond", "{{rate}}/sec", { rate: value })
    : t("duration.each", "{{time}} each", { time: value });
}

/** Reformat a tqdm time string for display.
 *
 * Elapsed (``estimate=false``) is an exact fact, so it shows real
 * seconds under a minute ("45 sec"). The remaining estimate is a guess,
 * so it stays coarse: a magnitude-scaled bucket prefixed with "about"
 * ("about 35 min"), and just "less than a minute" in the final stretch
 * — a second-by-second countdown on a guess churns and overstates its
 * precision. Falls back to the raw string if it can't be parsed. */
export function humanizeTqdmTime(raw: string, estimate = false): string {
  const sec = tqdmTimeToSeconds(raw);
  if (sec === null) return raw;
  if (estimate) {
    return sec < 60
      ? t("duration.lessThanMinute", "less than a minute")
      : t("duration.about", "about {{time}}", { time: humanizeDuration(bucketEstimate(sec)) });
  }
  return humanizeDuration(sec);
}
