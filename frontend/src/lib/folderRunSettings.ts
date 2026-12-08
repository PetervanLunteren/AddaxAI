/**
 * Last-used analysis settings, persisted in localStorage. One store shared by
 * both flows so "pre-fill from what I did last time" stays a single concept:
 *
 *   - The folder-run wizard exposes every field and writes them all on Start
 *     analysis, so folder run 2 starts identical to folder run 1.
 *   - The create-project dialog only exposes model + species, so it reads and
 *     writes just that subset (a merge — it never touches batch sizes,
 *     threshold, etc.). Creating a project therefore updates the shared model
 *     choice but leaves the folder-run-only params alone.
 *
 * Every field is optional and writes merge into the existing record, so a
 * subset write from the project dialog is safe and each field has a single
 * source of truth (no duplicated stores).
 *
 * Resuming an existing folder run seeds from that run's own project row
 * instead — the run's actual settings must win over "last used".
 *
 * The folder path is deliberately not stored: it's run-specific. Saved on
 * commit (Start analysis / project create), not on every keystroke, so we only
 * remember settings actually used. The data type is not here either: it is a
 * device-global preference with its own key (lib/data-type.ts), not a setting
 * of the last run. Missing models are NOT validated here; the forms'
 * model-status badges flag anything needing setup rather than silently
 * swapping the user's choice.
 */

import type { SeparateGroupBy } from "../api/folder-runs";
import type { MediaFilter } from "../api/types";

const KEY = "addaxai.folderRun.lastSettings";

/** Bumped when a stored record must not be restored as it is. A record
 *  loses what each version it predates took away; everything else in it
 *  is kept.
 *
 *  Version 2 (2026-10-19): the country and the species list used to be
 *  able to disagree, because a model switch kept the country and pruned
 *  the list. An older record loses both, so the user picks the country
 *  again.
 *
 *  Version 3 (2026-11-11): the video frame rate. Every video is tracked
 *  since 7.20.0 and the default went from 1 to 3 frames per second. The
 *  wizard writes every field on Start, so an older record holds a 1 that
 *  nobody chose, and each new folder run would be tracked at it. An
 *  older record loses the rate and the form falls back to its default. */
const VERSION = 3;

/** A stored record with a choice saved under the name it had before
 * events became sequences, read under its new name. The user's choice
 * survives the update; the old name is never written again. */
function renamed<T extends object>(stored: T, from: string, to: keyof T & string): T {
  const record = stored as Record<string, unknown>;
  if (!(from in record)) return stored;
  const { [from]: value, ...rest } = record;
  return { [to]: value, ...rest } as T;
}

export interface PersistedAnalysisSettings {
  detection_model_id?: string;
  classification_model_id?: string | null;
  embedding_model_id?: string | null;
  excluded_classes?: string[];
  country_code?: string | null;
  state_code?: string | null;
  detection_batch_size?: number | null;
  classification_batch_size?: number | null;
  embedding_batch_size?: number | null;
  counting_threshold?: number;
  classification_gate?: number;
  video_fps?: number;
  media_filter?: MediaFilter;
  detection_augment?: boolean;
  detection_image_size?: number | null;
  sequence_smoothing?: boolean;
  smoothing_strength?: "mild" | "normal" | "aggressive";
  taxonomic_rollup?: boolean;
  independence_interval?: number;
}

/**
 * Merge `patch` into the stored settings. The folder-run wizard passes the
 * full set (so it overwrites everything); the project dialog passes only the
 * model + species fields (leaving the rest intact).
 */
export function saveLastUsedSettings(
  patch: Partial<PersistedAnalysisSettings>,
): void {
  try {
    const prev = loadLastUsedSettings() ?? {};
    localStorage.setItem(
      KEY,
      JSON.stringify({ ...prev, ...patch, version: VERSION }),
    );
  } catch {
    // localStorage can be unavailable / full; remembering settings is
    // a convenience, not load-bearing, so swallow and move on.
  }
}

export function loadLastUsedSettings(): PersistedAnalysisSettings | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    const { version, ...stored } = parsed as PersistedAnalysisSettings & {
      version?: number;
    };
    const saved = version ?? 1;
    if (saved < 2) {
      delete stored.country_code;
      delete stored.state_code;
      delete stored.excluded_classes;
    }
    if (saved < 3) delete stored.video_fps;
    return renamed(stored, "event_smoothing", "sequence_smoothing");
  } catch {
    return null;
  }
}

// ── Save outputs step ───────────────────────────────────────────────
//
// Same idea as above: remember the last-used output choices so the next
// save starts where the user left off, in the folder-run Save step and
// the project image copies dialog alike. Saved on Save (the moment the
// user commits the outputs), not on every toggle. The output folder,
// the labels, the deployments and the file filters are deliberately not
// stored: they describe one export, not a preference.

const SAVE_OUTPUTS_KEY = "addaxai.folderRun.lastSaveOutputs";

export interface PersistedSaveOutputsSettings {
  exportEnabled: boolean;
  /** The spreadsheet output and its format. Written since the two
   * separate CSV / XLSX checkboxes became one row with a picker. */
  spreadsheet?: boolean;
  format?: "csv" | "tsv" | "xlsx";
  /** Add the frames table to the spreadsheet. Absent in older objects: off. */
  includeFrames?: boolean;
  /** Written by versions before that change. Still read so an existing
   * user's choice survives the upgrade; never written any more. */
  csv?: boolean;
  xlsx?: boolean;
  recognitionJson: boolean;
  /** Absent in objects stored by older versions; readers default to on. */
  summary?: boolean;
  mediaEnabled: boolean;
  groupBy: SeparateGroupBy;
  groupSequences: boolean;
  speciesLast: boolean;
  copyEmpties: boolean;
  drawBoxes: boolean;
  blur: boolean;
}

/**
 * Merge `patch` into the stored choices, like `saveLastUsedSettings`
 * above. The media hook writes the media fields and the folder-run form
 * writes the export fields, each from the surface that owns them, so a
 * project image copies export and a folder-run save share one record
 * without either wiping the other's half.
 */
export function saveLastUsedSaveOutputs(
  patch: Partial<PersistedSaveOutputsSettings>,
): void {
  try {
    const prev = loadLastUsedSaveOutputs() ?? {};
    localStorage.setItem(SAVE_OUTPUTS_KEY, JSON.stringify({ ...prev, ...patch }));
  } catch {
    // Convenience only; ignore storage failures.
  }
}

export function loadLastUsedSaveOutputs(): PersistedSaveOutputsSettings | null {
  try {
    const raw = localStorage.getItem(SAVE_OUTPUTS_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object") {
      return renamed(
        parsed as PersistedSaveOutputsSettings,
        "groupEvents",
        "groupSequences",
      );
    }
    return null;
  } catch {
    return null;
  }
}
