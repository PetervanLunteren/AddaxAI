/**
 * The independence interval a person can type.
 *
 * Two sequences of one camera are always more than two minutes apart (the
 * backend's SEQUENCE_GAP_SECONDS), so an interval of two minutes or less
 * joins nothing: it counts every sequence as its own event, like Disabled.
 * A typed value below that is therefore raised to it. 0 stays 0: Disabled.
 */

export const MIN_INTERVAL_SECONDS = 120;

/** The text of the custom minutes box as whole seconds. */
export function minutesToIntervalSeconds(text: string): number {
  const minutes = parseFloat(text);
  if (Number.isNaN(minutes) || minutes <= 0) return 0;
  return Math.max(MIN_INTERVAL_SECONDS, Math.round(minutes * 60));
}
