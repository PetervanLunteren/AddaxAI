/**
 * Datetime rendering helpers for observational timestamps.
 *
 * Observational datetimes (File.captured_at_local, Sequence.sequence_start_local,
 * etc.) come over the wire as ISO 8601 with the project's UTC offset, e.g.
 * "2013-01-26T08:25:00+03:00". The "08:25" part is the camera's wall-clock
 * time at the deployment location, and that's what the UI must always show
 * regardless of which timezone the viewer's browser is set to.
 *
 * The naive approach `new Date(iso).toLocaleTimeString(...)` parses to a
 * UTC moment and then converts to the viewer's local tz, which silently
 * shows the wrong hour for any user not in the project's timezone. These
 * helpers strip the offset and render the local components directly.
 *
 * See DEVELOPERS.md "Datetime conventions".
 */

import { formatLocale } from "./locale";

/**
 * Parse the local components of an ISO 8601 string with offset into a
 * Date object pinned to UTC, so subsequent `toLocaleString` calls with
 * `timeZone: "UTC"` render the camera's wall-clock time verbatim.
 *
 * Returns `null` if the input is null/undefined or doesn't look like an
 * ISO datetime.
 */
function parseLocalAsUtc(iso: string | null | undefined): Date | null {
  if (!iso) return null;
  // Strip any trailing offset (Z or ±hh:mm or ±hhmm) and append Z so the
  // browser treats the local components as UTC.
  const stripped = iso.replace(/(?:Z|[+-]\d{2}:?\d{2})$/, "");
  const d = new Date(stripped + "Z");
  return Number.isNaN(d.getTime()) ? null : d;
}

const UTC: Intl.DateTimeFormatOptions = { timeZone: "UTC" };

/**
 * Format the camera's wall-clock date portion (e.g. "26 Jan 2013").
 */
export function formatCameraDate(
  iso: string | null | undefined,
  options: Intl.DateTimeFormatOptions = { day: "numeric", month: "short", year: "numeric" },
  locale: string | string[] = formatLocale(),
): string {
  const d = parseLocalAsUtc(iso);
  if (!d) return "";
  return d.toLocaleDateString(locale, { ...options, ...UTC });
}

/**
 * Format the camera's wall-clock time portion (e.g. "08:25").
 */
export function formatCameraTime(
  iso: string | null | undefined,
  options: Intl.DateTimeFormatOptions = { hour: "2-digit", minute: "2-digit" },
  locale: string | string[] = formatLocale(),
): string {
  const d = parseLocalAsUtc(iso);
  if (!d) return "";
  return d.toLocaleTimeString(locale, { ...options, ...UTC });
}

/**
 * Format the camera's wall-clock date+time as a single string
 * (locale's default formatting).
 */
export function formatCameraDateTime(
  iso: string | null | undefined,
  options: Intl.DateTimeFormatOptions = {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  },
  locale: string | string[] = formatLocale(),
): string {
  const d = parseLocalAsUtc(iso);
  if (!d) return "";
  return d.toLocaleString(locale, { ...options, ...UTC });
}

/**
 * Return a Date object whose `getHours()`, `getMinutes()`, etc. read out
 * the camera's wall-clock components. Useful when callers need to compare
 * `same date?` / `same time?` between two observational timestamps without
 * rendering through Intl.
 */
export function asCameraDate(iso: string | null | undefined): Date | null {
  return parseLocalAsUtc(iso);
}

/**
 * Milliseconds for a naive wall-clock datetime string, pinned to UTC.
 *
 * All datetime-offset arithmetic must go through this and
 * `msToNaiveString`, never through `new Date(str).getTime()` in the
 * browser's timezone: the backend applies the offset to naive wall-clock
 * values, and an epoch difference taken across a DST transition in the
 * viewer's timezone is an hour off the wall-clock difference. That
 * mismatch silently shifted every corrected date by an hour.
 */
export function naiveDateMs(iso: string | null | undefined): number | null {
  return parseLocalAsUtc(iso)?.getTime() ?? null;
}

/**
 * Inverse of `naiveDateMs`: format UTC-pinned milliseconds back into a
 * naive `YYYY-MM-DDTHH:MM:SS` string (the `datetime-local` input format).
 */
export function msToNaiveString(ms: number): string {
  const d = new Date(ms);
  const pad = (n: number) => String(n).padStart(2, "0");
  return (
    `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}` +
    `T${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`
  );
}

/**
 * Format a plain `YYYY-MM-DD` date string (no time component, no tz) in
 * the viewer's locale, e.g. "1 Apr 2011" on en-GB or "Apr 1, 2011" on
 * en-US. Used for deployment bound dates which are stored as SQL Date.
 *
 * `timeZone: "UTC"` is important: `new Date("2024-01-01")` parses to
 * UTC midnight, and without the timeZone override `toLocaleDateString`
 * converts to the viewer's tz and can render the previous day in
 * western timezones.
 */
export function formatShortDate(
  date: string | null | undefined,
  locale: string | string[] = formatLocale(),
): string {
  if (!date) return "";
  const d = new Date(date);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString(locale, {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
}

/**
 * Compact relative time gap, e.g. `+45s`, `+25m`, `+1h25m`. Keeps exact
 * seconds within a minute (burst pacing carries meaning there) and rounds
 * away the finer unit as the gap grows. Shared by the Counts focus chip and
 * the filmstrip's per-frame gap labels.
 */
export function formatTimeOffset(seconds: number): string {
  const s = Math.round(seconds);
  if (s < 60) return `+${s}s`;
  // Under 10 minutes the seconds still carry meaning (burst pacing), so keep
  // the minute + second pair (1m15s). Past that, seconds are noise on a gap
  // that's clearly a separate encounter, so round to whole minutes.
  if (s < 600) {
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return rem ? `+${m}m${rem}s` : `+${m}m`;
  }
  const totalMin = Math.round(s / 60);
  if (totalMin < 60) return `+${totalMin}m`;
  const h = Math.floor(totalMin / 60);
  const mm = totalMin % 60;
  return mm ? `+${h}h${mm}m` : `+${h}h`;
}

/**
 * A position in a clip as a clock, "1:21:05" or "0:45": minutes and
 * seconds always, hours only when there are any. Shared by the filmstrip
 * frame labels and the detection detail's "N in".
 */
export function formatClipPosition(seconds: number): string {
  const total = Math.floor(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const ms = `${h ? String(m).padStart(2, "0") : m}:${String(s).padStart(2, "0")}`;
  return h ? `${h}:${ms}` : ms;
}
