/**
 * The species selection a form carries for its classification model: the
 * geofence country and US state and the excluded label names, or instead
 * a custom taxa list (`taxa_mapping`). The country
 * is only the preset the list was built from; the user may edit the list
 * after, so nothing re-derives one from the other. They stay matched by one
 * rule instead: a change of classification model clears all of it, and the
 * user picks the country again (submit already requires that for a
 * geofenced model).
 *
 * Before this rule the country survived a model switch while the list was
 * pruned to the names the new model happened to share. A SpeciesNet run
 * then said "Australia" and ran with 4 of 2,498 labels excluded
 * (2026-10-17). Every form with a classification model dropdown calls this
 * from the dropdown's change handler, never from an effect: an effect keyed
 * on the model id also fires on load and on restore, where nothing changed.
 */

import { t } from "i18next";
import type { FieldValues, Path, PathValue, UseFormSetValue } from "react-hook-form";
import { z } from "zod";
import type { TaxaMapping } from "../api/types";

const CLEARED = {
  country_code: null,
  state_code: null,
  excluded_classes: [] as string[],
  taxa_mapping: null,
};

/** The taxa list field of every form that carries a species selection. */
export const taxaMappingField = z
  .object({
    file_name: z.string(),
    text: z.string(),
    rows: z.array(z.object({ latin: z.string(), label: z.string() })),
  })
  .nullable()
  .optional();

/** The labels a taxa list produces, in file order, each once. */
export function mappedLabels(mapping: TaxaMapping): string[] {
  return [...new Set(mapping.rows.map((r) => r.label))];
}

/**
 * Clear the species selection via the form's setValue, marked dirty like
 * any other edit. The form `T` must carry these field names; the casts are
 * safe because every consumer's schema includes them (same shape as
 * `restoreAdvancedDefaults`).
 */
export function clearSpeciesSelection<T extends FieldValues>(
  setValue: UseFormSetValue<T>,
): void {
  for (const [key, value] of Object.entries(CLEARED)) {
    setValue(key as Path<T>, value as PathValue<T, Path<T>>, { shouldDirty: true });
  }
}

/** Sentinel country code for an explicit "All labels" choice. Kept out
 *  of the API: forms map it to null before sending (the backend knows
 *  only real ISO codes or null). It exists so forms can distinguish
 *  "user actively chose to run all labels" from "user has not chosen
 *  yet", which makes the country field a required choice. */
export const ALL_LABELS_CODE = "ALL";

/** The error a form shows when a geofenced classifier has no choice yet:
 *  no country, no taxa list and not "All labels". */
export const SPECIES_CHOICE_REQUIRED = t("speciesSelection.required", "Choose a country, a taxa list or All labels.");

/** Map a form-level country code to what the API accepts: the ALL
 *  sentinel becomes null (no geofence filter). Use at every payload
 *  build site that sends country_code to the backend. */
export function toApiCountryCode(
  code: string | null | undefined,
): string | null {
  return code === ALL_LABELS_CODE ? null : (code ?? null);
}

/** The inverse, for a stored project: the backend keeps "All labels" as
 *  null, and a run or project that exists was started with a choice, so
 *  null reads back as the explicit All labels choice, not as "not chosen
 *  yet". */
export function fromApiCountryCode(code: string | null | undefined): string {
  return code ?? ALL_LABELS_CODE;
}
