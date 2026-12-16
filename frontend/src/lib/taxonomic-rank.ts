/**
 * Shared taxonomic rank constants.
 *
 * Mirrors app/ml/taxonomic_rank.py on the backend. Strings are the wire
 * contract; keep them in sync.
 */

import { t } from "i18next";

export type TaxonomicRank =
  | "all"
  | "class"
  | "order"
  | "family"
  | "genus"
  | "species";

export const RANK_OPTIONS: { value: TaxonomicRank; label: string }[] = [
  { value: "all", label: t("rank.all", "Most specific") },
  { value: "species", label: t("rank.species", "Species") },
  { value: "genus", label: t("rank.genus", "Genus") },
  { value: "family", label: t("rank.family", "Family") },
  { value: "order", label: t("rank.order", "Order") },
  { value: "class", label: t("rank.class", "Class") },
];

export const DEFAULT_TAXONOMIC_RANK: TaxonomicRank = "all";

export function isTaxonomicRank(value: unknown): value is TaxonomicRank {
  return (
    value === "all" ||
    value === "class" ||
    value === "order" ||
    value === "family" ||
    value === "genus" ||
    value === "species"
  );
}
