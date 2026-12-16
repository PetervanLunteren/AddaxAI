/**
 * Short number for places where the full figure does not fit.
 *
 * 132, 1.3K, 12K. Used on the Labels page's tab chips, where a count of
 * several thousand has to sit inside a segmented control next to the
 * sort dropdown.
 *
 * `Intl.NumberFormat` does this natively, so there is no rounding of our
 * own to get wrong and it follows the user's locale.
 */

import { formatLocale } from "./locale";

export function compactNumber(value: number): string {
  return value.toLocaleString(formatLocale(), {
    notation: "compact",
    maximumFractionDigits: 1,
  });
}
