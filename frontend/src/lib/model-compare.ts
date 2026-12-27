/**
 * The logic of the "Compare models" page, without React: what a side
 * sends, which progress rows a run has, how the label pairs sort and
 * read, and the two CSV files.
 */

import { t } from "i18next";

import type {
  ComparisonLabel,
  ComparisonLevel,
  ComparisonLevelCounts,
  ComparisonPair,
  ComparisonRequest,
  ComparisonResult,
  ComparisonSide,
  JobResponse,
  TaxaMapping,
} from "../api/types";
import type { PhaseRowSpec } from "../components/analyses/AnalysisProgress";
import type { CsvCell } from "./csv";
import { viewCsv, type CsvFilters } from "./insights-csv";
import { getSpeciesNameMode, resolveSpeciesName, type SpeciesNameMode } from "./species-name-mode";
import { toApiCountryCode } from "./speciesSelection";
import { RANK_OPTIONS } from "./taxonomic-rank";

/** Class to species, the order of the result's level table. */
export const LEVELS: ComparisonLevel[] = ["class", "order", "family", "genus", "species"];

export const levelLabel = (level: ComparisonLevel) =>
  RANK_OPTIONS.find((r) => r.value === level)!.label;

/** One model block of the form, with the fields a project's form has. */
export interface SideForm {
  model_id: string;
  excluded_classes: string[];
  country_code: string | null;
  state_code: string | null;
  taxa_mapping: TaxaMapping | null;
}

/** A block with this model and no species selection yet. */
export function emptySide(modelId = ""): SideForm {
  return {
    model_id: modelId,
    excluded_classes: [],
    country_code: null,
    state_code: null,
    taxa_mapping: null,
  };
}

export function sideRequest(side: SideForm): ComparisonSide {
  return {
    model_id: side.model_id,
    excluded_classes: side.excluded_classes,
    country_code: toApiCountryCode(side.country_code),
    state_code: side.state_code,
    taxa_rows: side.taxa_mapping?.rows ?? [],
  };
}

/** A geofenced model needs a country, a taxa list or "All labels". */
export function lacksSpeciesChoice(side: SideForm, hasCountries: boolean): boolean {
  return hasCountries && !side.country_code && !side.taxa_mapping;
}

/** The run to watch and the last finished one, each with the request it
 *  was started with, and why the last run failed, if it did. Jobs come
 *  newest first. A job without a request came with an imported project
 *  and has no result here. */
export function currentComparison(jobs: JobResponse[]) {
  const own = jobs.filter((j) => j.payload);
  const pick = (...statuses: string[]) => {
    const job = own.find((j) => statuses.includes(j.status));
    return job ? { id: job.id, request: job.payload as unknown as ComparisonRequest } : null;
  };
  return {
    running: pick("running", "pending"),
    completed: pick("completed"),
    failure:
      own[0]?.status === "failed"
        ? own[0].error || t("queue.log.unknownError", "Unknown error")
        : null,
  };
}

/** The progress rows of a run: detection per kind of file, then one row
 *  per model. The same model on both sides runs once. */
export function comparisonRows(
  files: { videoCount: number; imageCount: number },
  sameModel: boolean,
): PhaseRowSpec[] {
  const rows: PhaseRowSpec[] = [];
  if (files.videoCount > 0) {
    rows.push({ label: t("analyses.phase.videoDetection", "Video detection"), phase: "video_detection" });
  }
  if (files.imageCount > 0) {
    rows.push({ label: t("analyses.phase.imageDetection", "Image detection"), phase: "image_detection" });
  }
  if (sameModel) {
    rows.push({ label: t("compare.run.bothModels", "Models A and B"), phase: "model_a" });
  } else {
    rows.push({ label: t("compare.side.a", "Model A"), phase: "model_a" });
    rows.push({ label: t("compare.side.b", "Model B"), phase: "model_b" });
  }
  return rows;
}

/**
 * The display names of one side's labels, by label. Two classes of a
 * model can share a name (the variants of one species share the Latin
 * one), and then the label is added, so two rows can be told apart.
 */
export function sideNames(
  labels: (ComparisonLabel | null)[],
  mode: SpeciesNameMode = getSpeciesNameMode(),
): Map<string, string> {
  const names = new Map<string, string>();
  for (const label of labels) {
    if (label) names.set(label.label, resolveSpeciesName(label, mode));
  }
  const uses = new Map<string, number>();
  for (const name of names.values()) uses.set(name, (uses.get(name) ?? 0) + 1);
  for (const [label, name] of names) {
    if (uses.get(name)! > 1) names.set(label, `${name} (${label.replace(/_/g, " ")})`);
  }
  return names;
}

/** A label pair with the names it shows and sorts by. */
export interface PairRow extends ComparisonPair {
  nameA: string;
  nameB: string;
}

export function pairRows(pairs: ComparisonPair[], mode?: SpeciesNameMode): PairRow[] {
  const namesA = sideNames(pairs.map((p) => p.a), mode);
  const namesB = sideNames(pairs.map((p) => p.b), mode);
  const none = t("compare.pairs.noLabel", "No label");
  return pairs.map((p) => ({
    ...p,
    nameA: p.a ? namesA.get(p.a.label)! : none,
    nameB: p.b ? namesB.get(p.b.label)! : none,
  }));
}

export type PairSortField = "nameA" | "nameB" | "count" | "level";
export type SortDir = "asc" | "desc";

/** Sorted copy; ties keep the most frequent pair first. By level, no
 *  agreement comes before class and species is the most. */
export function sortPairs(rows: PairRow[], field: PairSortField, dir: SortDir): PairRow[] {
  const sign = dir === "asc" ? 1 : -1;
  const depth = (row: PairRow) =>
    row.lowest_agreeing_level ? LEVELS.indexOf(row.lowest_agreeing_level) : -1;
  return [...rows].sort((x, y) => {
    const order =
      field === "count"
        ? x.count - y.count
        : field === "level"
          ? depth(x) - depth(y)
          : x[field].localeCompare(y[field]);
    return sign * order || y.count - x.count;
  });
}

/** A rank as it is written: "Vulpes vulpes" in full for a species. */
export function rankName(label: ComparisonLabel | null, level: ComparisonLevel): string | null {
  const value = label?.ranks[level];
  if (!value) return null;
  const genus = label.ranks.genus;
  const full = level === "species" && genus ? `${genus} ${value}` : value;
  return full.charAt(0).toUpperCase() + full.slice(1);
}

/** Whether the two labels of a pair are the same at one level. Null when a
 *  side does not name it: a model that stops higher up does not disagree. */
export function rankMatch(
  pair: ComparisonPair,
  level: ComparisonLevel,
): "same" | "different" | null {
  const a = rankName(pair.a, level);
  const b = rankName(pair.b, level);
  if (!a || !b) return null;
  if (a !== b) return "different";
  // The same name below a level that is not equal does not count as agreeing.
  const lowest = pair.lowest_agreeing_level;
  return lowest && LEVELS.indexOf(level) <= LEVELS.indexOf(lowest) ? "same" : null;
}

/** The labels of a side's taxa list, each once. */
export function taxaListLabels(side: ComparisonSide): string[] {
  return [...new Set(side.taxa_rows.map((row) => row.label))];
}

/** The labels a side excludes by hand, or nothing to list when there are
 *  too many to read: a country alone excludes over a thousand. */
export function listedExclusions(side: ComparisonSide): string[] {
  return side.excluded_classes.length <= 20 ? side.excluded_classes : [];
}

/** What the files are of, on every row: the folder, and each model with
 *  its species selection, because both sides can have the same model. */
function runColumns(request: ComparisonRequest): CsvFilters {
  const side = (name: "a" | "b", s: ComparisonSide): CsvFilters => [
    /* eslint-disable i18next/no-literal-string -- column names, the same in every language */
    [`model_${name}`, s.model_id],
    [`${name}_country`, s.country_code],
    [`${name}_state`, s.state_code],
    [`${name}_excluded_count`, s.excluded_classes.length],
    [`${name}_excluded_labels`, listedExclusions(s).join("; ")],
    [`${name}_taxa_list`, taxaListLabels(s).join("; ")],
    /* eslint-enable i18next/no-literal-string */
  ];
  return [["folder", request.folder], ...side("a", request.model_a), ...side("b", request.model_b)];
}

/** How many of the animals both models named got the same name, as a share
 *  of 1. Null when there is no such animal, which is not 0% agreement. */
export function agreeShare(level: ComparisonLevelCounts): number | null {
  return level.named_both > 0 ? level.agree / level.named_both : null;
}

/** The level table: one row per level. */
export function levelsCsv(result: ComparisonResult, request: ComparisonRequest): string {
  return viewCsv(
    ["level", "named_by_a", "named_by_b", "named_by_both", "agree", "agree_share", "boxes"],
    result.levels.map((l) => {
      const share = agreeShare(l);
      return [l.level, l.named_a, l.named_b, l.named_both, l.agree, share?.toFixed(4), result.boxes];
    }),
    runColumns(request),
  );
}

/** The label pairs, most frequent first, each side with its names and
 *  ranks. A box without a label has empty cells. */
export function pairsCsv(result: ComparisonResult, request: ComparisonRequest): string {
  const headers = (side: "a" | "b") =>
    ["label", "common_name", "scientific_name", ...LEVELS].map((name) => `${side}_${name}`);
  const cells = (label: ComparisonLabel | null): CsvCell[] => [
    label?.label,
    label?.common_name,
    label?.scientific_name,
    ...LEVELS.map((level) => rankName(label, level)),
  ];
  return viewCsv(
    [...headers("a"), ...headers("b"), "count", "lowest_agreeing_level"],
    result.pairs.map((p) => [...cells(p.a), ...cells(p.b), p.count, p.lowest_agreeing_level]),
    runColumns(request),
  );
}
