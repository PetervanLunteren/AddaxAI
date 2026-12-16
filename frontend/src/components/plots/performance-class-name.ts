/**
 * The name of one row or column of the performance views.
 *
 * Next to the real classes the backend adds buckets of its own ("other",
 * "Higher-level taxa", "No taxonomy"). Those and the detector's classes
 * are words of the app, so they follow the language. Any other class is
 * a species or taxon and keeps the name the caller passes in.
 */

import { t } from "i18next";

import { className } from "../../lib/class-name";

export function performanceClassName(
  classId: string,
  name: string,
  detectorClasses: string[],
): string {
  switch (classId) {
    case "other":
      return t("common.other", "Other");
    case "Higher-level taxa":
      return t("performance.class.higherLevel", "Higher-level taxa");
    case "No taxonomy":
      return t("performance.class.noTaxonomy", "No taxonomy");
    default:
      return detectorClasses.includes(classId) ? className(classId) : name;
  }
}
