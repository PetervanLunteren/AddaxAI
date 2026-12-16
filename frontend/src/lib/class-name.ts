/**
 * How a detector class reads on screen: "fish" is "Fish", or "Vis" in Dutch.
 *
 * The classes are the detectors' own words (`classes` in models.json) and
 * are stored and compared in English. Only what is shown goes through here.
 * A class without a text of its own is shown as it is, with a capital.
 */

import { t } from "i18next";

import { capitalize } from "./utils";

export function className(name: string): string {
  switch (name.toLowerCase()) {
    case "animal":
      return t("class.animal", "Animal");
    case "person":
      return t("class.person", "Person");
    case "vehicle":
      return t("class.vehicle", "Vehicle");
    case "fish":
      return t("class.fish", "Fish");
    case "elasmobranch":
      return t("class.elasmobranch", "Elasmobranch");
    case "unknown":
      return t("common.unknown", "Unknown");
    case "blank":
      return t("class.blank", "Blank");
    case "empty":
      return t("common.empty", "Empty");
    case "false detection":
      return t("class.falseDetection", "False detection");
    default:
      return capitalize(name);
  }
}
