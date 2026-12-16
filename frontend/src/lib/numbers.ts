/** Numbers for people, written the way the app's language does. */

import { formatLocale } from "./locale";

/** A count, with separators: "12,345" or "12.345". */
export const formatNumber = (value: number): string => value.toLocaleString(formatLocale());

/** A fixed number of decimals: "1.25" or "1,25". */
export const formatDecimals = (value: number, digits: number): string =>
  value.toLocaleString(formatLocale(), {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });

/** A share of 1 as a whole percentage: 0.36 is "36%" or "36 %". */
export const formatPercent = (share: number): string =>
  share.toLocaleString(formatLocale(), { style: "percent" });
