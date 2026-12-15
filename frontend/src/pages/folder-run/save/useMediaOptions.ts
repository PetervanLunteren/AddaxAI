/**
 * The media copies form: one hook for the folder-run Save step and the
 * project image copies dialog.
 *
 * Owns the option state (seeded from the last-used choices, except the
 * media confidence, which follows the project), the lookups
 * the rows need (label tree, deployment count, date bounds), the request
 * fields both the preview and the save send, and the preview query
 * itself. The two surfaces compose this with their own output folder and
 * submit; neither holds media state of its own, so they cannot drift.
 */

import { useMemo, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";

import { deploymentsApi } from "../../../api/deployments";
import { sequencesApi } from "../../../api/sequences";
import { exportApi } from "../../../api/export";
import { projectsApi } from "../../../api/projects";
import type { OutputPreview } from "../../../api/folder-runs";
import type { LabelTree } from "../../../api/types";
import { withCounts } from "../../../lib/taxonomy-utils";
import {
  FILTER_DEBOUNCE_MS,
  useDebouncedValue,
} from "../../../hooks/useDebouncedValue";
import { DEFAULT_COUNTING_THRESHOLD } from "../../../lib/confidence";
import {
  loadLastUsedSaveOutputs,
  saveLastUsedSaveOutputs,
} from "../../../lib/folderRunSettings";
import { getSpeciesNameMode } from "../../../lib/species-name-mode";
import {
  mediaRequestFields,
  nothingInScope as computeNothingInScope,
  type AnonymiseState,
  type MediaOptionsRequest,
  type SeparateState,
  type VisualiseState,
} from "./media-options";

export interface UseMediaOptionsParams {
  /** The project the copies come from. A folder run passes its run id,
   * which is its project id. */
  projectId: string;
  /** The project's detection threshold, which the media confidence
   * follows until the user moves it. Undefined while the project loads. */
  projectThreshold: number | undefined;
  /** The dialog has no master toggle for the media card: the copies are
   * the whole point of it. The folder-run card can be off. */
  alwaysEnabled?: boolean;
}

/** What the media rows and the preview panel read. */
export interface MediaFormHandles {
  /** For the rows that fetch for themselves (the deployment picker). */
  projectId: string;
  separate: SeparateState;
  setSeparate: (s: SeparateState) => void;
  /** What the media confidence reads while `separate.mediaThreshold` is
   * null, and what its reset goes back to. */
  projectThreshold: number;
  visualise: VisualiseState;
  setVisualise: (s: VisualiseState) => void;
  /** Off whenever `canBlur` is false, whatever was last saved. */
  anonymise: AnonymiseState;
  setAnonymise: (s: AnonymiseState) => void;
  /** The project can hold a person or a vehicle, the only things blur
   * touches. False on an underwater project: the row is hidden there. */
  canBlur: boolean;
  /** The project's label tree for the label picker, with its counts in
   * files once they are in; null without labels (the row is hidden). */
  labelTree: LabelTree | null;
  /** The label tree's counts are still on their way. */
  labelCountsLoading: boolean;
  /** Only a project with more than one deployment has something to
   * pick; a folder run has one and never shows the row. */
  showDeploymentPicker: boolean;
  /** First and last capture date in the project, for the date picker. */
  dateBounds: { min: string; max: string } | null;
  /** Nothing ticked in the deployment picker, or no label picked where
   * that means "nothing yet". The preview is not asked and the Start /
   * Save button stays off. */
  nothingInScope: boolean;
  /** The media fields the save sends, with the live slider value. */
  requestFields: MediaOptionsRequest;
  /** The preview for the current options (debounced). The last one
   * stays on screen while the next loads. */
  preview: OutputPreview | undefined;
  /** True until the preview matches the form as set: the debounce has
   * not fired yet or the request is in flight. The panel shows its
   * loading state only before the first result. */
  previewLoading: boolean;
  /** The options as set copy at least one file. Gates Start / Save on
   * both surfaces: a run with nothing to copy would only wipe the
   * previous addaxai-media. */
  hasFilesToCopy: boolean;
  /** Persist the layout and look choices for the next save, here or on
   * the other surface. Call it when the user commits. */
  remember: () => void;
}

export function useMediaOptions({
  projectId,
  projectThreshold: loadedThreshold,
  alwaysEnabled = false,
}: UseMediaOptionsParams): MediaFormHandles {
  const projectThreshold = loadedThreshold ?? DEFAULT_COUNTING_THRESHOLD;
  // Seed from the last-used choices (persisted on save), falling back to
  // the defaults. Loaded once on mount. The filters and the picks are
  // not persisted: they describe one export.
  const [persisted] = useState(loadLastUsedSaveOutputs);

  const [separate, setSeparate] = useState<SeparateState>(() => ({
    enabled: alwaysEnabled || (persisted?.mediaEnabled ?? false),
    groupBy: persisted?.groupBy ?? "flat",
    groupSequences: persisted?.groupSequences ?? true,
    speciesLast: persisted?.speciesLast ?? false,
    copyEmpties: persisted?.copyEmpties ?? false,
    mediaThreshold: null,
    includedLabelIds: [],
    likedOnly: false,
    verifiedOnly: false,
  }));
  const [visualise, setVisualise] = useState<VisualiseState>(() => ({
    enabled: persisted?.drawBoxes ?? false,
  }));
  const [storedAnonymise, setAnonymise] = useState<AnonymiseState>(() => ({
    enabled: persisted?.blur ?? false,
  }));
  // Blur only touches people and vehicles. A detector that never finds
  // either (the underwater ones) leaves nothing to blur, but a blur left
  // ticked from a camera trap run would still save every video as a
  // still image. Same key as the label picker, so no extra request.
  const { data: categories } = useQuery({
    queryKey: ["project-categories", projectId],
    queryFn: () => projectsApi.getCategories(projectId),
    enabled: !!projectId,
    staleTime: Infinity,
  });
  const canBlur =
    !categories || categories.includes("person") || categories.includes("vehicle");
  const anonymise = useMemo<AnonymiseState>(
    () => ({ enabled: storedAnonymise.enabled && canBlur }),
    [storedAnonymise.enabled, canBlur],
  );


  // Same key as the picker itself, so the count costs no extra request.
  const { data: deployments } = useQuery({
    queryKey: ["deployments", projectId],
    queryFn: () => deploymentsApi.list({ projectId }),
    enabled: !!projectId,
  });
  const { data: filterOptions } = useQuery({
    queryKey: ["sequence-filter-options", projectId],
    queryFn: () => sequencesApi.getFilterOptions(projectId),
    enabled: !!projectId,
  });
  // The label tree counted by file, so the picker reads "N files" per
  // species. Project-wide: a species absent from the picked deployments
  // simply yields no files.
  const shape = filterOptions?.label_tree ?? null;
  const { data: fileCounts } = useQuery({
    queryKey: ["label-counts", projectId, "file"],
    queryFn: () => sequencesApi.getLabelCounts(projectId, "file"),
    enabled: !!projectId && !!shape,
  });
  const labelTree = useMemo<LabelTree | null>(
    () =>
      shape && {
        ...shape,
        tree: fileCounts ? withCounts(shape.tree, fileCounts.counts) : shape.tree,
      },
    [shape, fileCounts],
  );

  const allLabelIds = labelTree?.all_leaf_ids ?? [];
  const nothingInScope = computeNothingInScope(separate);
  // The name toggle is read per render so the previewed leaf folders
  // match what the save will write.
  const requestFields = mediaRequestFields(
    separate,
    visualise,
    anonymise,
    allLabelIds,
    getSpeciesNameMode(),
    projectThreshold,
  );

  // One preview call per burst of changes: a slider drag, a quick run
  // of toggles. The controls stay live on the state; the query waits
  // until the form has been quiet for FILTER_DEBOUNCE_MS (the preview
  // does 3 SELECTs + a per-file loop, 1.6 s on 40k files).
  const previewFields = useDebouncedValue(requestFields, FILTER_DEBOUNCE_MS);
  // The debounced copy is a parse of the serialised fields, so compare by
  // content, as the debounce itself does.
  const fieldsSettled =
    JSON.stringify(previewFields) === JSON.stringify(requestFields);
  // Every field is in the key, so any change refetches and the preview
  // stays exact.
  const { data, isFetching, isPlaceholderData, isError } = useQuery({
    queryKey: ["media-preview", projectId, previewFields],
    queryFn: () => exportApi.previewImageCopies(projectId, previewFields),
    // Only with the copies on: on a large run the preview reads every box,
    // half a minute of work, and nothing else needs it.
    enabled:
      !!projectId && separate.enabled && !nothingInScope && fieldsSettled,
    staleTime: 30_000,
    placeholderData: keepPreviousData,
  });
  // A failed request must not leave the previous tree standing as if it
  // were the answer: the panel then shows its error state and nothing
  // can be started. While a new preview loads, the previous one stays
  // on screen as placeholder data, which is not loaded either.
  const preview = isError ? undefined : data;
  const previewLoading = isFetching || isPlaceholderData || !fieldsSettled;
  const hasFilesToCopy =
    !nothingInScope &&
    !previewLoading &&
    (preview?.in_scope_files ?? 0) > 0;

  const remember = () => {
    saveLastUsedSaveOutputs({
      // The dialog's card is always on; writing that would switch the
      // folder-run card on for the next run.
      ...(alwaysEnabled ? {} : { mediaEnabled: separate.enabled }),
      groupBy: separate.groupBy,
      groupSequences: separate.groupSequences,
      speciesLast: separate.speciesLast,
      copyEmpties: separate.copyEmpties,
      drawBoxes: visualise.enabled,
      // The stored choice, so an underwater save does not switch blur
      // off for the next camera trap run.
      blur: storedAnonymise.enabled,
    });
  };

  return {
    projectId,
    separate,
    setSeparate,
    projectThreshold,
    visualise,
    setVisualise,
    anonymise,
    setAnonymise,
    canBlur,
    labelTree,
    labelCountsLoading: !fileCounts,
    showDeploymentPicker: (deployments?.length ?? 0) > 1,
    dateBounds: filterOptions?.date_range ?? null,
    nothingInScope,
    requestFields,
    preview,
    previewLoading,
    hasFilesToCopy,
    remember,
  };
}
