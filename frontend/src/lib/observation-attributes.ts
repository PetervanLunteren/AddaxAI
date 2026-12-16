/**
 * What a person can record on a count row besides the number: sex, life
 * stage and behaviour. Mirrors `backend/app/core/observation_attributes.py`,
 * the same pairing as confidence.ts / confidence.py. The backend validates
 * against its copy, so a value that is not there is refused with a 422.
 *
 * Values are Camtrap DP's own (American spelling on the wire); the labels
 * are what the dropdowns show. Empty string in a select means unknown and
 * is sent as null.
 */

import { t } from "i18next";

export interface AttributeOption {
  value: string;
  label: string;
}

export const SEX_OPTIONS: AttributeOption[] = [
  { value: "female", label: t("sex.female", "Female") },
  { value: "male", label: t("sex.male", "Male") },
];

export const LIFE_STAGE_OPTIONS: AttributeOption[] = [
  { value: "adult", label: t("age.adult", "Adult") },
  { value: "subadult", label: t("age.subadult", "Subadult") },
  { value: "juvenile", label: t("age.juvenile", "Juvenile") },
];

export const BEHAVIOR_OPTIONS: AttributeOption[] = [
  { value: "traveling", label: t("behaviour.travelling", "Travelling") },
  { value: "foraging", label: t("behaviour.foraging", "Foraging") },
  { value: "resting", label: t("behaviour.resting", "Resting") },
  { value: "vigilance", label: t("behaviour.vigilance", "Vigilance") },
  { value: "drinking", label: t("behaviour.drinking", "Drinking") },
  { value: "grooming", label: t("behaviour.grooming", "Grooming") },
  { value: "courtship", label: t("behaviour.courtship", "Courtship") },
  { value: "nursing", label: t("behaviour.nursing", "Nursing") },
  { value: "aggression", label: t("behaviour.aggression", "Aggression") },
  { value: "marking", label: t("behaviour.marking", "Marking") },
];

/** The three dropdowns of a count row, in display order. */
export const OBSERVATION_ATTRIBUTES = [
  { field: "sex", label: t("common.sex", "Sex"), options: SEX_OPTIONS },
  // "Age" on screen: the panel is narrow and "Life stage" truncates. The
  // export column keeps Camtrap DP's `life_stage`.
  { field: "life_stage", label: t("common.age", "Age"), options: LIFE_STAGE_OPTIONS },
  { field: "behavior", label: t("common.behaviour", "Behaviour"), options: BEHAVIOR_OPTIONS },
] as const;

export type ObservationAttributeField =
  (typeof OBSERVATION_ATTRIBUTES)[number]["field"];
