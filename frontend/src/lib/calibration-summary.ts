/**
 * The calibration result of one label, in words.
 *
 * `curveSummary` is shown under the graph so the result can be read
 * without it. It states what the curve does and where it passes the
 * targets; it does not tell the person what to trust or what to check.
 * That is their call. `statusLine` is what a label shows before it has
 * a curve.
 */

import { t } from "i18next";
import type { CalibrationLabel, CalibrationThreshold } from "../api/calibration";
import { formatDecimals, formatPercent } from "./numbers";

const pct = (threshold: CalibrationThreshold): string => formatPercent(threshold.target);

/** "a", "a and b", "a, b and c". */
function list(items: string[]): string {
  if (items.length <= 1) return items.join("");
  return t("common.listAnd", "{{items}} and {{last}}", {
    items: items.slice(0, -1).join(", "),
    last: items[items.length - 1],
  });
}

/** "5 more wrong needed for a curve"; null once the minimum is reached. */
export function neededForCurve(row: CalibrationLabel): string | null {
  const right = row.right_needed;
  const wrong = row.wrong_needed;
  if (right > 0 && wrong > 0) {
    return t("calibration.needed.both", "{{right}} more right and {{wrong}} more wrong needed for a curve", { right, wrong });
  }
  if (right > 0) return t("calibration.needed.right", "{{right}} more right needed for a curve", { right });
  if (wrong > 0) return t("calibration.needed.wrong", "{{wrong}} more wrong needed for a curve", { wrong });
  return null;
}

/**
 * The line under a label's name while it has no curve: the share right
 * so far, the share the answers can vouch for, and what a curve still
 * needs. Null for a label with a curve or without answers.
 */
export function statusLine(row: CalibrationLabel): string | null {
  if (row.thresholds) return null;
  const judged = row.right + row.wrong;
  let share: string | null = null;
  if (judged > 0) {
    share =
      row.lower_bound === null
        ? t("calibration.status.share", "{{right}} of {{judged}} right", { right: row.right, judged })
        : t("calibration.status.shareBound", "{{right}} of {{judged}} right: at least {{percent}} right", {
            right: row.right,
            judged,
            percent: formatPercent(Math.floor(row.lower_bound * 100) / 100),
          });
  }
  const needed = row.unsure + judged > 0 ? neededForCurve(row) : null;
  return [share, needed].filter(Boolean).join(". ") || null;
}

export function curveSummary(row: CalibrationLabel, name: string): string {
  const thresholds = row.thresholds ?? [];
  if (thresholds.length === 0) return "";
  const reached = thresholds.filter((threshold) => threshold.score !== null);
  const missed = thresholds.filter((threshold) => threshold.score === null);

  const parts: string[] = [];
  if (reached.length === 0) {
    parts.push(
      t(
        "calibration.summary.noneReached",
        "Within the scores you answered, fewer than {{lowest}} of the {{name}} labels are right at every score, so no score reaches {{targets}}.",
        { lowest: pct(thresholds[0]), name, targets: list(thresholds.map(pct)) },
      ),
    );
  } else {
    parts.push(
      t(
        "calibration.summary.rises",
        "Reading from left to right, the share of right {{name}} labels rises with the score.",
        { name },
      ),
    );
    const passes = list(
      reached.map((threshold) =>
        t("calibration.summary.targetAt", "{{percent}} at {{score}}", {
          percent: pct(threshold),
          score: formatDecimals(threshold.score!, 2),
        }),
      ),
    );
    parts.push(
      missed.length
        ? t(
            "calibration.summary.passesSome",
            "It passes {{passes}}, and does not reach {{missed}} within the scores you answered.",
            { passes, missed: list(missed.map(pct)) },
          )
        : t("calibration.summary.passes", "It passes {{passes}}.", { passes }),
    );
  }
  parts.push(
    t(
      "calibration.summary.slider",
      "On the Labels page, the classification confidence slider under More selects the {{name}} labels below or above a score.",
      { name },
    ),
  );
  parts.push(
    t("calibration.summary.basedOn", {
      count: row.right + row.wrong,
      defaultValue_one: "Based on {{count}} answer. The shaded band is the 95% uncertainty.",
      defaultValue_other: "Based on {{count}} answers. The shaded band is the 95% uncertainty.",
    }),
  );
  return parts.join(" ");
}
