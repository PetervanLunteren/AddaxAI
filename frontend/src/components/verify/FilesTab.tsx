/**
 * FilesTab - the Files half of the Labels page.
 *
 * One tile per file, with its visible boxes drawn on it. The job here is
 * different from the crop grid's: not "is this label right?" but "is
 * this picture right?". So the unit is the file, the sorts are about
 * where a file sits rather than what it looks like, and the verdict is
 * one: Verify means every detection you can see is checked. For a
 * photo that is its boxes; for a clip it is every detection the AI
 * followed through it (one track each, its bars under the picture).
 * Weak boxes below the threshold are set aside as false detections,
 * the visible ones are signed off, and a box you draw first is one of
 * them.
 *
 * The Empty select under More narrows to the files where nothing
 * passed the threshold (the old Empties tab) or to the files where
 * something did. It rests on "all".
 *
 * Shares its filter state with the crop grid through the `lbl_*` URL
 * params (see `labels-filters.ts`), so switching tabs keeps the site,
 * date and confidence the user set.
 */

import { t } from "i18next";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { formatNumber } from "../../lib/numbers";
import { Trans } from "react-i18next";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { Loader2, Maximize2, Minimize2 } from "lucide-react";
import { toast } from "sonner";

import { detectionsApi } from "../../api/detections";
import { fileQueryOptions, filesApi } from "../../api/files";
import { labelsApi } from "../../api/labels";
import { projectQueryOptions } from "../../api/projects";
import { useLabelOptions } from "../../hooks/useLabelOptions";
import {
  shortcutSlotFromKey,
  useShortcutLabels,
} from "../../hooks/useShortcutLabels";
import { cardBoxes, uncheckedCards } from "../../lib/track-utils";
import { resolveSpeciesName } from "../../lib/species-name-mode";
import { labelMajority } from "./label-majority";
import { BulkActionBar } from "./BulkActionBar";
import { formatConfidencePct } from "../../lib/confidence";
import {
  invalidateAfterDetectionAction,
  type DetectionActionKind,
} from "../../lib/invalidate-label-queries";
import { Button } from "../ui/button";
import { Callout } from "../ui/callout";
import { FilesGrid } from "./FilesGrid";
import { GridEmptyState } from "./GridEmptyState";
import { LabelsKeyboardPopover } from "./LabelsKeyboardPopover";
import { MOD, type Shortcut } from "./shortcuts";
import { keepOnScreen, nextAfterActed, selectOnClick } from "./grid-selection";
import { FileDetailModal } from "./FileDetailModal";
import { SignOffDialog } from "./SignOffDialog";
import { LabelsSettings } from "./LabelsSettings";
import { SortSelector } from "./SortSelector";
import { useFilesSort, useTileSize } from "./labels-settings";
import type { FilesSort } from "./labels-settings";
import { VerifyFilterBar } from "./VerifyFilterBar";
import {
  VerifyGuideLink,
  VerifyProgressPill,
  VerifyToolbar,
  VerifyToolbarIcon,
} from "./VerifyToolbar";
import {
  fromFilterBarFilters,
  lblFiltersFromSearchParams,
  lblFiltersToSearchParams,
  toFilterBarFilters,
  type LabelsFilterState,
} from "./labels-filters";
import { useLabelsProgress } from "./useLabelsProgress";
import { useUndoStack } from "./useUndoStack";
import { warmFiles } from "./warm-files";
import { useWideModeControls } from "./wide-mode";
import type {
  LabelsFileItem,
  LabelsFilesParams,
  LabelsFilesResponse,
  VerifySort,
} from "../../api/types";
import type { ReactNode } from "react";

const PAGE_SIZE = 48;

// The crop grid's keys, at file scope: a label action reaches every
// visible box of the selected files. In the viewer the same keys act on
// the selected box, or on every box of the picture when none is
// selected. Viewer-only extras at the end.
const FILES_SHORTCUTS: readonly Shortcut[] = [
  [t("shortcuts.keys.click", "Click"), t("shortcuts.action.select", "Select")],
  [
    t("shortcuts.keys.modClick", "{{mod}} + Click", { mod: MOD }),
    t("shortcuts.action.toggleSelect", "Toggle select"),
  ],
  [
    t("shortcuts.keys.shiftClick", "Shift + Click"),
    t("shortcuts.action.extendRange", "Extend range"),
  ],
  [t("shortcuts.keys.doubleClick", "Double-click"), t("shortcuts.action.openFile", "Open file")],
  [
    t("shortcuts.keys.clickOutside", "Click outside"),
    t("shortcuts.action.deselectAll", "Deselect all"),
  ],
  [t("shortcuts.keys.enter", "Enter"), t("shortcuts.action.verify", "Verify")],
  [`${MOD} + A`, t("shortcuts.action.selectPage", "Select all on this page")],
  ["E", t("shortcuts.action.nextSequence", "Select next sequence to check (sequence sort)")],
  [
    t("shortcuts.keys.backspace", "X / Backspace"),
    t("shortcuts.action.markFalse", "Mark false detection"),
  ],
  ["U", t("shortcuts.action.markUnknown", "Mark unknown (unidentifiable)")],
  ["R", t("shortcuts.action.relabel", "Relabel")],
  ["M", t("shortcuts.action.matchMajority", "Relabel to most common")],
  ["1 - 9", t("shortcuts.action.savedLabel", "Apply a saved label")],
  [`${MOD} + Z`, t("shortcuts.action.undoLabel", "Undo last label action")],
  [
    t("shortcuts.keys.esc", "Esc"),
    t("shortcuts.action.escFiles", "Deselect; in the viewer, stop drawing or close"),
  ],
  // Viewer only.
  ["← / →", t("shortcuts.action.browseFiles", "Previous / next file")],
  [
    t("shortcuts.keys.shiftArrows", "Shift + ← / →"),
    t("shortcuts.action.browseFrames", "Previous / next frame"),
  ],
  [
    t("shortcuts.keys.shiftScroll", "Shift + scroll"),
    t("shortcuts.action.browseFrames", "Previous / next frame"),
  ],
  [t("shortcuts.keys.scroll", "Scroll"), t("shortcuts.action.zoom", "Zoom the picture")],
  ["V", t("shortcuts.action.markCorrect", "Mark correct, then the next one")],
  ["D", t("shortcuts.action.drawBox", "Draw a box")],
  ["B", t("shortcuts.action.hideBoxes", "Hide or show the boxes")],
  [t("shortcuts.keys.holdI", "Hold I"), t("shortcuts.action.showStored", "Show all stored boxes")],
  ["F", t("shortcuts.action.flag", "Flag for review")],
  ["P", t("shortcuts.action.play", "Play a video / back to its frame")],
  [
    t("shortcuts.keys.tab", "Tab / Shift + Tab"),
    t("shortcuts.action.nextBox", "Select the next / previous box"),
  ],
];
const FILES_SORT_MODES: readonly VerifySort[] = [
  "path",
  "sequences",
  "newest",
  "oldest",
  "random",
];

interface FilesTabProps {
  projectId: string;
  toolbarExtra?: ReactNode;
  onSelectionChange?: (count: number) => void;
  /** Boxes not yet checked in the Detections tab, for the pointer shown
   *  when this grid runs out. */
  otherTabLeft?: number;
  /** Files not signed off in this tab, and every label in scope, so the
   *  empty state can tell "you finished" from "your filters are hiding
   *  the rest". */
  thisTabLeft?: number;
  totalLabels?: number;
  onSwitchTab?: () => void;
  /** Take the user to where the detection threshold is set. Supplied by
   *  the host because the control is a route in projects mode and a
   *  slideout in a folder run. Without it the note still names the
   *  setting, it just cannot offer the trip. */
  onEditThreshold?: () => void;
}

export function FilesTab({
  projectId,
  toolbarExtra,
  onSelectionChange,
  otherTabLeft = 0,
  thisTabLeft = 0,
  totalLabels = 0,
  onSwitchTab,
  onEditThreshold,
}: FilesTabProps) {
  const [searchParams, setSearchParams] = useSearchParams();
  const queryClient = useQueryClient();
  const { wide, toggle: toggleWide } = useWideModeControls();

  const [sort, setSort] = useFilesSort();
  const [seed, setSeed] = useState<number | null>(null);
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const anchorRef = useRef<string | null>(null);
  const [openIndex, setOpenIndex] = useState<number | null>(null);
  const [tileSize, setTileSize] = useTileSize();

  const { data: project } = useQuery({
    ...projectQueryOptions(projectId),
  });

  const filters = useMemo(() => {
    const f = lblFiltersFromSearchParams(searchParams);
    // The slider here is clamped at the project threshold ("empty" is
    // defined by that one setting, never by a transient control), so a
    // below-floor minimum can only be a leftover from digging down on
    // the Detections tab. Dropped rather than displayed: a chip for a
    // filter that does nothing reads as working.
    const thr = project?.counting_threshold;
    if (
      thr !== undefined &&
      f.min_confidence !== undefined &&
      f.min_confidence <= thr
    ) {
      delete f.min_confidence;
    }
    return f;
  }, [searchParams, project?.counting_threshold]);
  const progress = useLabelsProgress(projectId, filters);

  // A file handed over by the Detections modal's "Open in files view":
  // ask the list where the file sits under the current filters and
  // sort (`find`), land the grid on that page and open the viewer
  // there, so next and previous continue through the list exactly as
  // if the tile had been clicked. A file the view does not hold
  // (usually: already verified while the view shows unverified) widens
  // the verification filter to "all files", visibly, and asks again.
  // A file even that cannot reach (a box filter it no longer matches)
  // falls back to a one-file viewer, so the link always shows the
  // file. One-shot: the param is consumed and removed so back/reload
  // does not reopen it.
  const [soloItem, setSoloItem] = useState<LabelsFileItem | null>(null);
  const [pendingOpenId, setPendingOpenId] = useState<string | null>(null);
  // The track a card handed over with the file (`lbl_track`); the viewer
  // opens the clip on it. Cleared with the viewer.
  const [pendingTrackId, setPendingTrackId] = useState<string | null>(null);
  const openSolo = useCallback((fid: string) => {
    filesApi
      .get(fid)
      .then((f) => {
        setSoloItem({
          id: f.id,
          deployment_id: f.deployment_id,
          file_path: f.file_path,
          file_type: f.file_type,
          captured_at_local: f.captured_at_local,
          verified: f.verified,
          width_px: f.width_px ?? null,
          height_px: f.height_px ?? null,
          sequence_id: null,
        });
      })
      .catch((err: Error) => toast.error(err.message));
  }, []);

  const setFilters = useCallback(
    (next: LabelsFilterState) => {
      setSearchParams((prev) => lblFiltersToSearchParams(next, prev), {
        replace: true,
      });
      setPage(0);
    },
    [setSearchParams],
  );

  // "all" is the page default: every file, empty or not.
  const empty = filters.empty ?? "all";

  // Both memoised so they can be dependencies without rebuilding every
  // caller that reads them once a render.
  const baseParams: LabelsFilesParams = useMemo(
    () => ({
      site_ids: filters.site_ids,
      date_from: filters.date_from,
      date_to: filters.date_to,
      labels: filters.labels,
      min_confidence: filters.min_confidence,
      max_confidence: filters.max_confidence,
      min_label_confidence: filters.min_label_confidence,
      max_label_confidence: filters.max_label_confidence,
      empty,
      flagged: filters.flagged,
      favorited: filters.favorited,
    }),
    [filters, empty],
  );

  const listParams: LabelsFilesParams = useMemo(
    () => ({
      ...baseParams,
      // "unverified" is the page default: the job is what you have not
      // looked at yet.
      verification: filters.verification ?? "unverified",
      sort,
      seed,
      skip: page * PAGE_SIZE,
      limit: PAGE_SIZE,
    }),
    [baseParams, filters.verification, sort, seed, page],
  );

  const { data, isLoading, isFetching, isPlaceholderData } = useQuery({
    queryKey: ["labels-files", projectId, listParams],
    queryFn: () => labelsApi.files(projectId, listParams),
    // Page, sort and filters are all in the key, so touching any of them
    // is a new query and the grid would otherwise blank out and remount
    // 48 tiles, each re-requesting its thumbnail. Hold the old page
    // until the new one lands, dimmed, with the spinner in the toolbar
    // saying why. Same as the Counts grid (`VerifyView`).
    placeholderData: (prev) => prev,
    // The list waits for the viewer to close (`closeViewer`): a refetch
    // while it is open takes signed-off files out from under it, and the
    // viewer then shows a file further on that the next Enter signs off
    // unseen. A stale list would otherwise refetch when the window is
    // shown again or the network returns.
    refetchOnWindowFocus: openIndex === null,
    refetchOnReconnect: openIndex === null,
  });

  // Warm the next page while this one is being worked: its list row,
  // then each file's detail and thumbnail (`warmFiles`). Clicking Next
  // then paints instantly with the boxes already drawn, instead of a
  // wall of grey. Skipped while the current page is still the held-over
  // placeholder, so the prefetch never competes with the fetch the user
  // is actually waiting on.
  useEffect(() => {
    if (!data || isPlaceholderData) return;
    const nextSkip = (page + 1) * PAGE_SIZE;
    if (nextSkip >= data.total) return;
    const nextParams = { ...listParams, skip: nextSkip };
    queryClient
      .prefetchQuery({
        queryKey: ["labels-files", projectId, nextParams],
        queryFn: () => labelsApi.files(projectId, nextParams),
      })
      .then(() => {
        const next = queryClient.getQueryData<LabelsFilesResponse>([
          "labels-files",
          projectId,
          nextParams,
        ]);
        warmFiles(
          queryClient,
          (next?.items ?? []).map((i) => i.id),
        );
      });
  }, [data, isPlaceholderData, page, listParams, projectId, queryClient]);

  const items = useMemo(() => data?.items ?? [], [data]);

  // The consumption of `lbl_file` (see the comment on `soloItem`).
  // Lives below the list query because it probes with the very
  // `listParams` the grid uses; the guard makes reruns harmless once
  // the param is gone.
  useEffect(() => {
    const fid = searchParams.get("lbl_file");
    if (!fid) return;
    setPendingTrackId(searchParams.get("lbl_track"));
    setSearchParams(
      (prev) => {
        const sp = new URLSearchParams(prev);
        sp.delete("lbl_file");
        sp.delete("lbl_track");
        return sp;
      },
      { replace: true },
    );
    const probe = { ...listParams, skip: 0, limit: 1, find: fid };
    (async () => {
      try {
        let res = await labelsApi.files(projectId, probe);
        if (
          res.find_index == null &&
          (filters.verification ?? "unverified") !== "all"
        ) {
          res = await labelsApi.files(projectId, {
            ...probe,
            verification: "all",
          });
          if (res.find_index != null) {
            setFilters({ ...filters, verification: "all" });
          }
        }
        if (res.find_index != null) {
          setPage(Math.floor(res.find_index / PAGE_SIZE));
          setPendingOpenId(fid);
        } else {
          openSolo(fid);
        }
      } catch (err) {
        toast.error((err as Error).message);
      }
    })();
  }, [
    searchParams,
    setSearchParams,
    listParams,
    filters,
    setFilters,
    projectId,
    openSolo,
  ]);

  // The page the handoff picked has to land before the viewer can point
  // at an index in it. If the file is not on the loaded page after all
  // (its rank moved between the probe and the fetch), show it alone
  // rather than opening the viewer on a neighbour.
  useEffect(() => {
    if (!pendingOpenId || !data || isPlaceholderData) return;
    const idx = items.findIndex((i) => i.id === pendingOpenId);
    setPendingOpenId(null);
    if (idx >= 0) setOpenIndex(idx);
    else openSolo(pendingOpenId);
  }, [pendingOpenId, data, isPlaceholderData, items, openSolo]);

  // How many the view holds ignoring the checked filter. Only fetched
  // when the grid has come back empty, which is the one moment the
  // difference matters: "you verified all 12 here" versus "nothing
  // matched at all" are different messages and this is what tells them
  // apart. Costs nothing while there is anything to show.
  const { data: viewIgnoringChecked } = useQuery({
    queryKey: ["labels-files-view-total", projectId, baseParams],
    queryFn: () => labelsApi.files(projectId, { ...baseParams, limit: 1 }),
    enabled: !isLoading && (data?.total ?? 0) === 0,
  });
  const viewCountIgnoringChecked = viewIgnoringChecked?.total ?? 0;
  const orderedIds = useMemo(() => items.map((i) => i.id), [items]);
  const total = data?.total ?? 0;
  const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const floor = data?.floor ?? project?.counting_threshold ?? 0;

  // The counts follow the same rule as the Detections tab: a verify
  // refreshes them once the clicks stop, a change of label at once.
  const verifiedFilterOn = (filters.verification ?? "unverified") !== "all";
  const refreshCounts = useCallback(
    (kind: DetectionActionKind) =>
      invalidateAfterDetectionAction(queryClient, projectId, kind, verifiedFilterOn),
    [projectId, queryClient, verifiedFilterOn],
  );
  const refresh = useCallback(
    (kind: DetectionActionKind) => {
      queryClient.invalidateQueries({ queryKey: ["labels-files", projectId] });
      refreshCounts(kind);
    },
    [projectId, queryClient, refreshCounts],
  );

  // The viewer changes files while it is open, and some of those
  // changes take the file out of this list: sign it off and it is no
  // longer unverified. Refetching there would pull the file out from
  // under the person still working on it, so the counts update and the
  // list waits for the viewer to close.
  const listDirtyRef = useRef(false);
  const refreshCountsNow = useCallback(
    (kind: DetectionActionKind) => {
      listDirtyRef.current = true;
      refreshCounts(kind);
    },
    [refreshCounts],
  );
  const closeViewer = useCallback(() => {
    setOpenIndex(null);
    setPendingTrackId(null);
    if (listDirtyRef.current) {
      listDirtyRef.current = false;
      queryClient.invalidateQueries({ queryKey: ["labels-files", projectId] });
    }
  }, [projectId, queryClient]);

  /**
   * The viewer reached the end of this page. Fetch what comes next and
   * hand it a fresh list instead of shutting it, so a long run of files
   * is one pass rather than 48 files and a reopen.
   *
   * The viewer holds a spinner while this runs, and that is what makes
   * it safe: its index points into `items`, so the two would disagree
   * for a render if the list swapped underneath it.
   *
   * On the page default, "unverified", the files just signed off leave
   * the result set, so the same page number refills with what follows
   * and nothing is skipped. On the other verification filters they stay
   * put, so there is nothing new to show and the viewer closes, exactly
   * as it did before.
   */
  const [loadingMore, setLoadingMore] = useState(false);
  const continueViewer = useCallback(async () => {
    setLoadingMore(true);
    try {
      // Verifies are fired and not awaited, so that holding Enter moves
      // between files at typing speed rather than at network speed. The
      // last of them is therefore still in flight when we get here, and
      // fetching now asks the server a question it cannot answer yet:
      // measured, the GET went out 14 ms before its own PATCH, so the
      // file just signed off came back at the top of the next batch and
      // the run stepped over it a second time. Bounded, because a wedged
      // request must not strand the viewer on a spinner; falling through
      // costs a repeat, never a lost verdict.
      for (let i = 0; i < 40 && queryClient.isMutating() > 0; i++) {
        await new Promise((resolve) => setTimeout(resolve, 50));
      }
      const fresh = await labelsApi.files(projectId, listParams);
      queryClient.setQueryData(["labels-files", projectId, listParams], fresh);
      listDirtyRef.current = false;
      const next = fresh.items.findIndex((i) => !i.verified);
      setOpenIndex(next === -1 ? null : next);
    } catch (err) {
      // Fall back to what used to happen: shut the viewer and let the
      // grid refresh itself. `closeViewer`, not `setOpenIndex(null)`,
      // because the list is still dirty from the verifies just made.
      toast.error((err as Error).message);
      closeViewer();
    } finally {
      setLoadingMore(false);
    }
  }, [projectId, listParams, queryClient, closeViewer]);

  // The parent hides the step nav while anything is selected: tell it
  // the size, and 0 on unmount. Same as the Detections grid.
  useEffect(() => {
    onSelectionChange?.(selected.size);
    return () => onSelectionChange?.(0);
  }, [selected.size, onSelectionChange]);

  // The selection is only ever tiles on screen, the rule Cmd+A states
  // below. A page, filter or sort change, or a refetch that drops a
  // file, takes the files that left out of it, so no key acts on a file
  // the user cannot see. Keyed on the list alone: undo selects files
  // that are still on their way back into it.
  useEffect(() => {
    setSelected((prev) => keepOnScreen(orderedIds, prev));
  }, [orderedIds]);

  // Click / shift-range / cmd-toggle come from `grid-selection.ts`, the
  // same module the crop grid uses, so the gestures are identical.
  const handleSelect = useCallback(
    (fileId: string, e: React.MouseEvent) => {
      const result = selectOnClick(
        orderedIds,
        anchorRef.current,
        fileId,
        e,
        selected,
      );
      anchorRef.current = result.anchor;
      setSelected(result.ids);
    },
    [orderedIds, selected],
  );

  const clearSelection = useCallback(() => {
    anchorRef.current = null;
    setSelected(new Set());
  }, []);

  /** After a bulk action, select the file sliding into the freed slot,
   *  so a repeated pass never needs the mouse again. Same rule as the
   *  crop grid. */
  const advanceAfter = useCallback(
    (actedIds: string[]) => {
      // `orderedIds` is still the pre-action order here: the refetch
      // that removes the acted rows is kicked off after this runs.
      const next = nextAfterActed(orderedIds, actedIds);
      if (next === null) {
        clearSelection();
        return;
      }
      anchorRef.current = next;
      setSelected(new Set([next]));
    },
    [orderedIds, clearSelection],
  );

  // Undo: one history for this tab and its viewer. Every action pushes
  // the before-state the server returned with it, and undo writes that
  // back (`useUndoStack`): the file's sign-off and every box it touched,
  // the rejected weak ones included. The tiles then refetch what
  // changed; the viewer adds its own follow-up (`FileDetailModal`).
  // While the viewer is open the list only goes dirty, the same rule as
  // every other change made from the viewer (see `refreshCountsNow`).
  // In the grid the restored files are selected, as the crop grid does,
  // so the next key acts on what undo put back. An undo can put labels
  // back, so it counts as a change of label.
  const undo = useUndoStack(({ snapshot, detections }) => {
    const fileIds = new Set(snapshot.files.map((f) => f.file_id));
    for (const d of detections) fileIds.add(d.file_id);
    for (const id of fileIds) {
      queryClient.invalidateQueries({ queryKey: ["file", id] });
    }
    if (openIndex !== null) {
      refreshCountsNow("change");
      return;
    }
    refresh("change");
    anchorRef.current = fileIds.values().next().value ?? null;
    setSelected(fileIds);
  });

  // Verify and unverify, one mutation. Unverify takes the sign-off back
  // and leaves the labels alone. After either the selection advances,
  // because the acted files leave the view they were found in (the
  // default view shows unverified files, a "Verified" view the others).
  const setChecked = useMutation({
    mutationFn: ({ ids, verified }: { ids: string[]; verified: boolean }) =>
      filesApi.bulkVerify(ids, verified),
    onSuccess: (r, { ids }) => {
      // No success toast: this is the repeated action on this page, and
      // the result is already on screen. The files leave the grid, the
      // selection moves to the next one, and the progress bar ticks.
      // Matches the crop grid, which stays quiet on a verify too. Errors
      // still toast.
      undo.push(r.before);
      advanceAfter(ids);
      refresh("verify");
      // The tiles draw from the file detail, which the verify changed.
      for (const id of ids) {
        queryClient.invalidateQueries({ queryKey: ["file", id] });
      }
    },
    onError: (err: Error) => toast.error(err.message),
  });

  /** The sign-off, with a brake when the selection holds a clip: a tile
   *  cannot show its two thousand tracks, so the dialog says how many
   *  would count as verified without a look (`SignOffDialog`, the Files
   *  viewer's). Photos go straight through, as always: one glance at
   *  the tile covers every box. The counts come from the cards the
   *  tiles already hold. */
  const [signOff, setSignOff] = useState<{
    ids: string[];
    clips: number;
    detections: number;
    unchecked: number;
  } | null>(null);
  const requestSignOff = useCallback(
    async (selectedIds: string[]) => {
      if (setChecked.isPending) return;
      // Only files on the page. Right after an undo the restored files
      // are selected before they are back in the list, and a clip that
      // is not found here would pass for a photo and skip the confirm.
      const byId = new Map(items.map((i) => [i.id, i]));
      const ids = selectedIds.filter((id) => byId.has(id));
      if (ids.length === 0) return;
      const clipIds = ids.filter((id) => byId.get(id)?.file_type === "video");
      if (clipIds.length === 0) {
        setChecked.mutate({ ids, verified: true });
        return;
      }
      try {
        const threshold = project?.counting_threshold ?? 0;
        const clips = await Promise.all(
          clipIds.map((id) => queryClient.fetchQuery(fileQueryOptions(id, "cards"))),
        );
        setSignOff({
          ids,
          clips: clips.length,
          detections: clips.reduce((n, f) => n + cardBoxes(f, threshold).length, 0),
          unchecked: clips.reduce((n, f) => n + uncheckedCards(f, threshold).length, 0),
        });
      } catch (err) {
        toast.error((err as Error).message);
      }
    },
    [setChecked, items, project?.counting_threshold, queryClient],
  );

  // ── Bulk box actions, the crop grid's set at file scope ──────────
  // One mechanism behind X / U / M / R / number keys and their buttons: apply a
  // label to every visible box of the selected files. The tiles already
  // hold each file's detail in the query cache, so collecting the box
  // ids costs nothing beyond a cache read; `fetchQuery` covers a tile
  // whose fetch has not landed yet.
  const threshold = project?.counting_threshold ?? 0;
  const { options: labelOptions, isLoading: labelOptionsLoading } =
    useLabelOptions(project?.classification_model_id ?? null, projectId);
  const { shortcutLabels, updateShortcutLabels } = useShortcutLabels(projectId);
  const [relabelOpen, setRelabelOpen] = useState(false);
  // Fix for keyboard double-fire: the bar's buttons disable while a
  // mutation is pending, but M/X/2 on the keyboard have no such gate.
  const bulkBusyRef = useRef(false);

  const visibleBoxesOf = useCallback(
    async (fileIds: string[]) => {
      // The cards are what a bulk action acts on, and the tiles already
      // hold them, so this is usually a cache hit.
      const files = await Promise.all(
        fileIds.map((id) => queryClient.fetchQuery(fileQueryOptions(id, "cards"))),
      );
      return files.flatMap((f) => cardBoxes(f, threshold));
    },
    [queryClient, threshold],
  );

  const applyLabelToSelection = useCallback(
    async (label: string | null, category: string | undefined) => {
      const fileIds = [...selected];
      if (fileIds.length === 0) return;
      if (bulkBusyRef.current) return;
      bulkBusyRef.current = true;
      try {
        const boxes = await visibleBoxesOf(fileIds);
        if (boxes.length === 0) {
          toast.info(t("files.toast.noBoxes", "No visible boxes in the selection"));
          return;
        }
        const boxIds = boxes.map((b) => b.id);
        const r = await detectionsApi.bulkRelabel(boxIds, label, category);
        undo.push(r.before);
        // Relabelling verifies the boxes, so the files roll up to
        // verified and leave the default (unverified) view; advance the
        // selection exactly as a verify does.
        advanceAfter(fileIds);
        refresh("change");
        for (const id of fileIds) {
          queryClient.invalidateQueries({ queryKey: ["file", id] });
        }
      } catch (err) {
        toast.error((err as Error).message);
      } finally {
        bulkBusyRef.current = false;
      }
    },
    [selected, visibleBoxesOf, advanceAfter, refresh, queryClient, undo],
  );

  // The selection's majority, from the page cache, for the bar button's
  // own text; the shared helper keeps the rule identical to the crop
  // grid's Match majority and the viewer's M.
  const selectionMajority = useMemo(() => {
    const boxes = [];
    for (const id of selected) {
      const f = queryClient.getQueryData(fileQueryOptions(id, "cards").queryKey);
      if (!f) continue;
      boxes.push(...cardBoxes(f, threshold));
    }
    return labelMajority(boxes);
  }, [selected, threshold, queryClient]);

  const matchMajority = useCallback(async () => {
    const fileIds = [...selected];
    if (fileIds.length === 0 || bulkBusyRef.current) return;
    // The bar button's own text comes from the tile cache
    // (`selectionMajority`), but the action must not: tiles still
    // fetching would make that a majority of whatever happened to be
    // loaded. Fetch the full set (cached tiles cost nothing) and let
    // `applyLabelToSelection` reuse it from the cache.
    const boxes = await visibleBoxesOf(fileIds);
    const mode = labelMajority(boxes);
    if (!mode) {
      toast.info(t("labels.toast.noLabels", "No labels in selection to apply"));
      return;
    }
    applyLabelToSelection(mode.label, mode.category);
  }, [selected, visibleBoxesOf, applyLabelToSelection]);

  // Grid keyboard, matching the crop grid: Escape clears the selection,
  // Enter acts on it. Skipped while the viewer is open, which owns the
  // keyboard for the file it is showing.
  useEffect(() => {
    if (openIndex !== null) return;
    const onKey = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (signOff) return; // the confirm has the keyboard
      // Keys inside a popover (the toolbar's sliders and toggles)
      // belong to the popover: without this, Escape on a focused
      // slider also cleared the selection.
      if (
        e.target instanceof HTMLElement &&
        e.target.closest("[data-radix-popper-content-wrapper]")
      ) {
        return;
      }
      if (e.key === "Escape" && selected.size > 0) {
        e.preventDefault();
        clearSelection();
      } else if (e.key === "Enter" && selected.size > 0) {
        e.preventDefault();
        void requestSignOff([...selected]);
      } else if (e.key === "a" && (e.metaKey || e.ctrlKey)) {
        // Select everything on screen, like the crop grid. "On screen"
        // is this page, not all 229: the action would otherwise reach
        // files the user has not looked at and cannot see.
        e.preventDefault();
        anchorRef.current = orderedIds[0] ?? null;
        setSelected(new Set(orderedIds));
      } else if (e.key === "z" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        undo.undo();
      } else if (
        (e.key === "x" || e.key === "X" || e.key === "Backspace" ||
          e.key === "Delete") &&
        !e.ctrlKey && !e.metaKey && selected.size > 0
      ) {
        e.preventDefault();
        // eslint-disable-next-line i18next/no-literal-string -- a stored label
        applyLabelToSelection("false detection", undefined);
      } else if (
        (e.key === "u" || e.key === "U") &&
        !e.ctrlKey && !e.metaKey && selected.size > 0
      ) {
        e.preventDefault();
        applyLabelToSelection("unknown", undefined);
      } else if (
        (e.key === "m" || e.key === "M") &&
        !e.ctrlKey && !e.metaKey && selected.size > 0
      ) {
        e.preventDefault();
        matchMajority();
      } else if (
        (e.key === "r" || e.key === "R") &&
        !e.ctrlKey && !e.metaKey && selected.size > 0
      ) {
        e.preventDefault();
        setRelabelOpen((v) => !v);
      } else if (shortcutSlotFromKey(e) !== null && selected.size > 0) {
        const slot = shortcutLabels[shortcutSlotFromKey(e)!];
        if (slot) {
          e.preventDefault();
          applyLabelToSelection(slot.label, slot.category);
        }
      } else if (
        (e.key === "e" || e.key === "E") &&
        !e.ctrlKey &&
        !e.metaKey &&
        sort === "sequences"
      ) {
        // Same key as the crop grid: select the first sequence on this
        // page that still has an unverified file, whole burst at once,
        // and bring it into view. A no-op in the other sorts, where
        // sequences are not contiguous.
        e.preventDefault();
        let i = 0;
        while (i < items.length) {
          const sequenceId = items[i].sequence_id;
          let j = i;
          while (j < items.length && items[j].sequence_id === sequenceId) j++;
          const run = items.slice(i, j);
          if (run.some((f) => !f.verified)) {
            const ids = run.map((f) => f.id);
            anchorRef.current = ids[0];
            setSelected(new Set(ids));
            // The sequence's divider to the top of the viewport, exactly
            // where the crop grid's E puts it (`scrollToDetection`
            // targets the divider row with align "start"), so the two
            // tabs land the eye in the same place.
            const divider = document.querySelector(
              `[data-sequence-divider="${sequenceId ?? "none"}"]`,
            );
            (divider ?? document.querySelector(`[data-file-id="${ids[0]}"]`))
              ?.scrollIntoView({ block: "start" });
            break;
          }
          i = j;
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [
    openIndex,
    selected,
    clearSelection,
    requestSignOff,
    signOff,
    orderedIds,
    sort,
    items,
    undo,
    applyLabelToSelection,
    matchMajority,
    shortcutLabels,
  ]);

  // Which files the page shows, with what the Empty filter narrows to.
  const showing = {
    from: formatNumber(page * PAGE_SIZE + 1),
    to: formatNumber(page * PAGE_SIZE + items.length),
    total: formatNumber(total),
  };
  const showingText =
    empty === "show_only"
      ? t("files.page.showingEmpty", {
          count: total,
          ...showing,
          defaultValue_one: "Showing {{from}}-{{to}} of {{total}} file with nothing found",
          defaultValue_other: "Showing {{from}}-{{to}} of {{total}} files with nothing found",
        })
      : empty === "hide"
        ? t("files.page.showingDetections", {
            count: total,
            ...showing,
            defaultValue_one: "Showing {{from}}-{{to}} of {{total}} file with detections",
            defaultValue_other: "Showing {{from}}-{{to}} of {{total}} files with detections",
          })
        : t("files.page.showing", {
            count: total,
            ...showing,
            defaultValue_one: "Showing {{from}}-{{to}} of {{total}} file",
            defaultValue_other: "Showing {{from}}-{{to}} of {{total}} files",
          });

  // The "Count detections above" setting, named as a link when the host
  // can navigate to it (a route in projects mode, a slideout in a
  // folder run). Shared by the empties callout and the slider's clamp
  // caption, so the two can never name it differently.
  const thresholdSettingName = t("settings.analysis.threshold", "Count detections above");
  const thresholdSettingLink = onEditThreshold ? (
    <button
      type="button"
      onClick={onEditThreshold}
      className="underline underline-offset-2 hover:no-underline"
    >
      {thresholdSettingName}
    </button>
  ) : (
    <>{thresholdSettingName}</>
  );

  return (
    <div className="space-y-4">
      <VerifyFilterBar
        filters={toFilterBarFilters(filters)}
        onChange={(fp) => setFilters(fromFilterBarFilters(fp, filters))}
        projectId={projectId}
        classificationModelId={project?.classification_model_id ?? null}
        detectionFloor={project?.counting_threshold ?? 0}
        countBy="file"
        // Liked / flagged as on Counts, plus the Empty select and the
        // confidence ranges under More. Each range means "at
        // least one box in it": the Detections rules lifted to files
        // (see `get_labels_files`). Clamped at the project threshold,
        // unlike Detections: this surface can never show a
        // sub-threshold box (Verify signs off what is drawn), so the
        // slider must not pretend to reach below.
        showLikedFlaggedEmpty
        showEmpty
        emptyDefault="all"
        confidenceFloorMode="clamp"
        clampReason={
          <Trans
            i18nKey="files.threshold.minimum"
            defaults="The minimum is your <setting/> setting ({{confidence}})."
            values={{ confidence: formatConfidencePct(project?.counting_threshold ?? 0) }}
            components={{ setting: thresholdSettingLink }}
          />
        }
        verificationDefault="unverified"
      />

      <VerifyToolbar>
        {toolbarExtra}
        <SortSelector
          sort={sort}
          seed={seed}
          availableSorts={FILES_SORT_MODES}
          onChange={(next, nextSeed) => {
            setSort(next as FilesSort);
            setSeed(nextSeed ?? null);
            setPage(0);
          }}
        />
        {/* Same icons in the same order as the Detections tab: full width,
            help, keyboard, tile size, then the progress pill. */}
        <div className="ml-auto flex items-center gap-1">
          <VerifyToolbarIcon
            icon={wide ? Minimize2 : Maximize2}
            title={wide ? t("labels.toolbar.exitFullWidth", "Exit full width") : t("labels.toolbar.fullWidth", "Full width")}
            onClick={toggleWide}
            active={wide}
          />
          <VerifyGuideLink step="labels" />
          <LabelsKeyboardPopover
            shortcuts={FILES_SHORTCUTS}
            labelSlots={{
              shortcutLabels,
              onShortcutLabelsChange: updateShortcutLabels,
              labelOptions,
              labelOptionsLoading,
              projectId,
            }}
          />
          <LabelsSettings tileSize={tileSize} onTileSizeChange={setTileSize} />
          <div className="ml-2">
            <VerifyProgressPill
              pct={progress.pct}
              label="verified"
              title={progress.title}
            />
          </div>
        </div>
      </VerifyToolbar>

      {/* Only while the Empty filter is narrowing to empties: that is
          the one view where "empty" needs defining. One sentence, because
          the setting's own name says what it does. Naming where it lives
          is gone too: it is a link, and that is a location the note
          would otherwise have to word per mode. */}
      {empty === "show_only" && (
        <Callout variant="info" size="compact">
          {/* The project's threshold, not `floor`. `floor` is the
              effective one, which the confidence slider drags down, so
              quoting it made the sentence claim the setting was 1% when
              it was really 20%. The slider is a lens; this sentence is
              about the setting it names. */}
          <Trans
            i18nKey="files.threshold.empty"
            defaults="A file counts as empty when nothing was found with a detection confidence above {{confidence}}, the threshold set with <setting/>."
            values={{ confidence: formatConfidencePct(project?.counting_threshold ?? floor) }}
            components={{ setting: thresholdSettingLink }}
          />
        </Callout>
      )}

      {isLoading ? (
        <div className="flex h-64 items-center justify-center">
          <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
        </div>
      ) : items.length === 0 ? (
        <GridEmptyState
          thisTabLeft={thisTabLeft}
          otherTabLeft={otherTabLeft}
          totalLabels={totalLabels}
          viewFinished={viewCountIgnoringChecked > 0}
          viewCount={viewCountIgnoringChecked}
          tabHasNothing={viewCountIgnoringChecked === 0}
          kind="files"
          onClearFilters={() => setFilters({})}
          onSwitchTab={onSwitchTab}
        />
      ) : (
        <>
          <FilesGrid
            // Dimmed while the tiles on screen belong to the previous
            // page, so held-over content never reads as the answer to
            // what you just asked for. Same cue as the Counts grid.
            className={isPlaceholderData ? "opacity-60" : undefined}
            items={items}
            selectedIds={selected}
            onSelect={handleSelect}
            detectionThreshold={project?.counting_threshold ?? 0}
            tileSize={tileSize}
            groupBySequence={sort === "sequences"}
            onSelectSequence={(ids) => setSelected(new Set(ids))}
            onBackgroundClick={clearSelection}
            onOpen={(item: LabelsFileItem) =>
              setOpenIndex(items.findIndex((i) => i.id === item.id))
            }
          />

          {/* Count and paging share one row, the Counts grid's idiom
              ("Showing 1-50 of 1040 sequences"). The count used to be its
              own line above the grid, which duplicated the tab chip a
              few pixels higher and pushed the tiles down for one
              number. Always rendered: on a single filtered page,
              "Showing 1-6 of 6 files with nothing found" is the only
              place the filter's exact result appears. */}
          <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
            <Button
              variant="outline"
              size="sm"
              disabled={page === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
            >
              {t("files.page.previous", "Previous")}
            </Button>
            <span className="text-sm text-muted-foreground">
              {showingText}
              {isFetching && ` ${t("files.page.loading", "(loading...)")}`}
            </span>
            <Button
              variant="outline"
              size="sm"
              disabled={page >= pageCount - 1}
              onClick={() => setPage((p) => p + 1)}
            >
              {t("files.page.next", "Next")}
            </Button>
          </div>
        </>
      )}

      {/* The Detections grid's bar, verbatim: `performAction` maps each
          button to this tab's file-scoped implementation (every visible
          box of the selected files) while the presentation stays one
          component, so the two grids cannot drift. Verify and Unverify
          are immediate, like Enter, and undo is the safety net. Signing
          off a clip is the one exception: it verifies every animal in it,
          so `SignOffDialog` says how many first. */}
      {signOff && (
        <SignOffDialog
          open
          onOpenChange={(open) => {
            if (!open) setSignOff(null);
          }}
          clips={signOff.clips}
          detections={signOff.detections}
          unchecked={signOff.unchecked}
          onConfirm={() => setChecked.mutate({ ids: signOff.ids, verified: true })}
        />
      )}
      <BulkActionBar
        selectedIds={selected}
        onDeselectAll={clearSelection}
        labelOptions={labelOptions}
        labelOptionsLoading={labelOptionsLoading}
        onActionComplete={() => {}}
        showUnverify={items.some((i) => selected.has(i.id) && i.verified)}
        performAction={(action) => {
          if (action === "verify") {
            return requestSignOff([...selected]);
          } else if (action === "unverify") {
            setChecked.mutate({ ids: [...selected], verified: false });
          } else if (action === "false") {
            // eslint-disable-next-line i18next/no-literal-string -- a stored label
            return applyLabelToSelection("false detection", undefined);
          } else if (action === "unknown") {
            return applyLabelToSelection("unknown", undefined);
          } else {
            return applyLabelToSelection(
              action.relabel.label,
              action.relabel.category,
            );
          }
        }}
        onMatchMajority={matchMajority}
        majorityLabel={
          selectionMajority ? resolveSpeciesName(selectionMajority) : null
        }
        projectId={projectId}
        relabelOpen={relabelOpen}
        onRelabelOpenChange={setRelabelOpen}
        onUndo={undo.undo}
        canUndo={undo.canUndo}
      />

      <FileDetailModal
        projectId={projectId}
        items={soloItem ? [soloItem] : items}
        index={soloItem ? 0 : openIndex}
        onIndexChange={soloItem ? () => {} : setOpenIndex}
        onClose={soloItem ? () => { setSoloItem(null); setPendingTrackId(null); } : closeViewer}
        onExhausted={soloItem ? () => { setSoloItem(null); setPendingTrackId(null); } : continueViewer}
        loadingMore={soloItem ? false : loadingMore}
        onChanged={refreshCountsNow}
        openTrackId={pendingTrackId}
        undo={undo}
      />
    </div>
  );
}
