/**
 * LabelsTab - orchestrates the embedding-driven label grid.
 *
 * Manages its own filter state (independent from Sequences / Files tabs) via
 * lbl_* URL params. Provides sort/search mode via segmented control,
 * selection model, and coordinates toolbar, grid, bulk actions, settings,
 * and detail sheet.
 */

import { t } from "i18next";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { formatNumber, formatPercent } from "../../lib/numbers";
import { useSearchParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  FILTER_DEBOUNCE_MS,
  useDebouncedValue,
} from "../../hooks/useDebouncedValue";
import {
  AlertTriangle,
  Check,
  Layers,
  Loader2,
  Maximize2,
  Minimize2,
} from "lucide-react";
import { toast } from "sonner";
import {
  labelsApi,
  type LabelsProgressEvent,
} from "../../api/labels";
import { detectionsApi } from "../../api/detections";
import { tracksApi } from "../../api/tracks";
import type { TrackDetectionsResponse } from "../../api/types";
import { trackFrameAsCard } from "../../lib/track-utils";
import { projectsApi, projectQueryOptions } from "../../api/projects";
import { sitesApi } from "../../api/sites";
import { scopeFilters, scopeText } from "../../lib/label-scope";
import {
  SIMILAR_COUNT_DEFAULT,
  SIMILAR_FETCH_LIMIT,
  similarNeedsRefill,
  similarOpen,
} from "../../lib/find-similar";
import { API_BASE_URL } from "../../lib/api-client";
import { Button } from "../ui/button";
import { SlowHint } from "./SlowHint";
import { Callout } from "../ui/callout";
import { Card, CardContent } from "../ui/card";
import { Progress } from "../ui/progress";
import {
  DEFAULT_CLASSIFICATION_GATE,
  MD_OUTPUT_CONFIDENCE_THRESHOLD,
} from "../../lib/confidence";
import { invalidateProjectData } from "../../lib/invalidate-project";
import { overallProgressPct } from "../../lib/labels-progress";
import { resolveSpeciesName } from "../../lib/species-name-mode";
import {
  fromFilterBarFilters,
  lblFiltersFromSearchParams,
  lblFiltersToSearchParams,
  toFilterBarFilters,
  type LabelsFilterState,
  type LabelsVerification,
} from "./labels-filters";
import { nextAfterActed, selectOnClick } from "./grid-selection";
import { FocusedViewBar } from "./FocusedViewBar";
import { FindSimilarControls } from "./FindSimilarControls";
import { labelMajority, type LabelMajority } from "./label-majority";
import {
  shortcutSlotFromKey,
  useShortcutLabels,
} from "../../hooks/useShortcutLabels";
import { GridEmptyState } from "./GridEmptyState";
import { CropGrid } from "./CropGrid";
import type { CropGridHandle } from "./CropGrid";
import { BulkActionBar } from "./BulkActionBar";
import { DetectionDetailModal } from "./DetectionDetailModal";
import { SuggestionsToolbarPill } from "./SuggestionsToolbarPill";
import { VerifyFilterBar } from "./VerifyFilterBar";
import { SortSelector } from "./SortSelector";
import { useWideModeControls } from "./wide-mode";
import {
  VerifyGuideLink,
  VerifyProgressPill,
  VerifyToolbar,
  VerifyToolbarIcon,
} from "./VerifyToolbar";
import { LabelsSettings } from "./LabelsSettings";
import { LabelsKeyboardPopover } from "./LabelsKeyboardPopover";
import { MOD, type Shortcut } from "./shortcuts";
import {
  persistLabelsSetting,
  readLabelsSettings,
  useTileSize,
} from "./labels-settings";
import { LabelsWelcomePopover } from "./LabelsWelcomePopover";
import { ReEmbedModal } from "../projects/ReEmbedModal";
import { useLabelsProgress } from "./useLabelsProgress";
import { useUndoStack } from "./useUndoStack";
import { useLabelOptions } from "../../hooks/useLabelOptions";
import type {
  CohortItem,
  SearchResponse,
  SortResponse,
  DetectionSummary,
  LabelFilters,
  LabelSort,
  SequenceFilterParams,
  UndoSnapshot,
  VerifySort,
} from "../../api/types";
import {
  invalidateAfterDetectionAction,
  invalidateAfterVerify,
  invalidateLabelQueries,
  type DetectionActionKind,
} from "../../lib/invalidate-label-queries";

// Labels dropdown, kept deliberately small: browse look-alikes or
// review by sequence. Low-confidence triage is the confidence slider's
// job, not a sort mode. Suggestions is a third mode reached via the
// toolbar pill, not this list.
const CROPS_SHORTCUTS: readonly Shortcut[] = [
  [t("shortcuts.keys.click", "Click"), t("shortcuts.action.select", "Select")],
  [
    t("shortcuts.keys.modClick", "{{mod}} + Click", { mod: MOD }),
    t("shortcuts.action.toggleSelect", "Toggle select"),
  ],
  [
    t("shortcuts.keys.shiftClick", "Shift + Click"),
    t("shortcuts.action.extendRange", "Extend range"),
  ],
  [
    t("shortcuts.keys.doubleClick", "Double-click"),
    t("shortcuts.action.openDetail", "Open detail"),
  ],
  [
    t("shortcuts.keys.clickOutside", "Click outside"),
    t("shortcuts.action.deselectAll", "Deselect all"),
  ],
  [t("shortcuts.keys.enter", "Enter"), t("shortcuts.action.verifySelected", "Verify selected")],
  [
    t("shortcuts.keys.backspace", "X / Backspace"),
    t("shortcuts.action.markFalse", "Mark false detection"),
  ],
  ["U", t("shortcuts.action.markUnknown", "Mark unknown (unidentifiable)")],
  ["R", t("shortcuts.action.relabelSelected", "Relabel selected")],
  ["M", t("shortcuts.action.matchSelection", "Relabel to most common in selection")],
  [`${MOD} + A`, t("shortcuts.action.selectAll", "Select all")],
  ["E", t("shortcuts.action.nextSequence", "Select next sequence to check (sequence sort)")],
  ["T", t("shortcuts.action.openFrames", "Open the frames of the selected animal (videos)")],
  [`${MOD} + Z`, t("shortcuts.action.undo", "Undo last action")],
  [t("shortcuts.keys.esc", "Esc"), t("shortcuts.action.escCrops", "Deselect / close")],
  // Viewer only.
  ["← / →", t("shortcuts.action.browseDetections", "Previous / next detection")],
  ["A", t("shortcuts.action.takeSuggestion", "Take the label the similar crops suggest")],
  ["B", t("shortcuts.action.hideBoxes", "Hide or show the boxes")],
  ["D", t("shortcuts.action.drawBox", "Draw a box")],
  ["F", t("shortcuts.action.flagFile", "Flag the file for review")],
];

const LABELS_SORT_MODES: readonly VerifySort[] = [
  "similarity",
  "sequences",
];

/**
 * IDs of the first sequence that still has an unverified crop in view.
 *
 * The "By sequence" sort lays each sequence's crops out contiguously, so we
 * walk the list, take each contiguous run of one sequence_id, and return
 * the first run that contains an unverified crop. Returns every in-view
 * crop of that sequence (matching what the user sees under the filters),
 * so the existing bulk shortcuts act on the whole sequence at once. Empty
 * when nothing is left to verify.
 */
function firstUnverifiedSequenceDetectionIds(
  detections: DetectionSummary[],
): string[] {
  let i = 0;
  while (i < detections.length) {
    const sequenceId = detections[i].sequence_id;
    let j = i;
    while (j < detections.length && detections[j].sequence_id === sequenceId) j++;
    const run = detections.slice(i, j);
    if (run.some((d) => !d.verified)) return run.map((d) => d.detection_id);
    i = j;
  }
  return [];
}

interface LabelsTabProps {
  projectId: string;
  classificationModelId: string | null;
  /** Fires when the size of the active bulk selection changes. The
   *  folder-run Labels step uses it to hide its sticky Back / Continue
   *  bar while a selection is live, so the BulkActionBar doesn't sit
   *  on top of it and the user can't accidentally advance mid-action. */
  onSelectionChange?: (count: number) => void;
  /** Extra control rendered at the start of the toolbar row. The
   *  folder-run Labels step slots its "Analysis settings" button here. */
  toolbarExtra?: ReactNode;
  /** Bumping this re-runs the sort even when filters are unchanged.
   *  Used to refresh the grid after a reprocess rewrites labels. */
  refreshSignal?: number;
  /** Files not yet signed off in the Files tab, for the pointer shown
   *  when this grid runs out. */
  otherTabLeft?: number;
  /** Unverified labels in this tab, and every label in scope. Both feed
   *  the empty state so it can tell "you finished" from "your filters
   *  are hiding the rest". */
  thisTabLeft?: number;
  totalLabels?: number;
  onSwitchTab?: () => void;
}

// ── Labels filter state (independent from Sequences / Files filters) ──

function toLabelFilters(f: LabelsFilterState): LabelFilters {
  // The Verified filter scopes the sort server-side so the cap counts the
  // pool the user is actually looking at. "unverified" is the default;
  // "all" omits the clause.
  const ver = f.verification ?? "unverified";
  return {
    labels: f.labels,
    site_ids: f.site_ids,
    date_from: f.date_from,
    date_to: f.date_to,
    min_confidence: f.min_confidence,
    max_confidence: f.max_confidence,
    min_label_confidence: f.min_label_confidence,
    max_label_confidence: f.max_label_confidence,
    verified: ver === "all" ? undefined : ver === "verified",
    flagged: f.flagged === "all" ? undefined : f.flagged,
    favorited: f.favorited === "all" ? undefined : f.favorited,
  };
}

/** The filters a sort runs with.
 *
 *  Suggestions compare each crop with its look-alikes inside the scope,
 *  the sites and dates (`lib/label-scope.ts`), which is the pool the
 *  toolbar pill counts. The selection stays out: it would remove voters
 *  as well as rows. "Verified" left an empty grid that said all
 *  suggestions were reviewed, and a label filter left nothing to
 *  disagree with. Those filters wait in the URL until Back. The backend
 *  holds the same rule and adds the counting threshold.
 */
function sortFilters(sort: LabelSort, f: LabelsFilterState): LabelFilters {
  return sort === "suggestions" ? scopeFilters(f) : toLabelFilters(f);
}

/** Most common label among the selected detections (`labelMajority`
 *  over the selection). Drives both the Match-majority action and the
 *  label shown on its button, so the two never diverge. */
function selectionMajority(
  detections: DetectionSummary[],
  idSet: Set<string>,
): LabelMajority | null {
  return labelMajority(detections.filter((d) => idSet.has(d.detection_id)));
}

// Only suggest narrowing once the dataset is big enough that the wait
// is real and narrowing is genuinely the fix. Below this the tip is
// noise, and it gives bad advice: similarity ordering and suggestions
// both get better with more crops, so we don't want to nudge users on
// small sets toward a smaller, worse-quality view. Site is left out of
// the wording on purpose: a folder run is effectively one site, so
// only species and date narrow it there.
const NARROW_TIP_MIN_TOTAL = 5000;

/**
 * Loading state for the Labels grid. Shows a real progress bar
 * while the subprocess streams `progress` sequences; falls back to an
 * indeterminate spinner during the brief window before the first
 * sequence arrives.
 *
 * `sort` is the sort that is running, which decides how the phases
 * share the bar (see `overallProgressPct`).
 */
function LabelsLoadingState({
  progress,
  message,
  hint,
  sort,
}: {
  progress: LabelsProgressEvent | null;
  sort: LabelSort;
  /** Under the spinner, when there is no progress to show. */
  message?: string;
  /** One line more, when the wait has a reason worth saying. */
  hint?: ReactNode;
}) {
  const phaseLabel = progress
    ? PHASE_LABELS[progress.phase] ?? progress.phase
    : null;
  const overallPct = progress ? overallProgressPct(progress, sort) : 0;
  const showNarrowTip = (progress?.total ?? 0) >= NARROW_TIP_MIN_TOTAL;

  return (
    <div className="flex flex-col items-center gap-3 w-full max-w-sm mx-auto">
      {progress ? (
        <>
          <Progress value={overallPct} className="h-2" />
          <p className="text-xs text-muted-foreground">
            {phaseLabel} ({formatPercent(overallPct / 100)})
          </p>
        </>
      ) : (
        <>
          <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
          {message && <p className="text-xs text-muted-foreground">{message}</p>}
        </>
      )}
      {showNarrowTip && (
        <p className="text-xs text-muted-foreground">
          {t("labels.loading.narrowTip", "Narrow the filters to speed this up.")}
        </p>
      )}
      {hint}
    </div>
  );
}

const PHASE_LABELS: Record<LabelsProgressEvent["phase"], string> = {
  detections: t("labels.loading.detections", "Loading detections"),
  load: t("labels.loading.embeddings", "Loading embeddings"),
  sort: t("labels.loading.sort", "Ordering by similarity"),
  neighbors: t("labels.loading.neighbors", "Comparing neighbours"),
};

export function LabelsTab({
  projectId,
  classificationModelId,
  onSelectionChange,
  toolbarExtra,
  refreshSignal,
  otherTabLeft = 0,
  thisTabLeft = 0,
  totalLabels = 0,
  onSwitchTab,
}: LabelsTabProps) {
  const [searchParams, setSearchParams] = useSearchParams();
  const queryClient = useQueryClient();

  // ── Own filter state from URL lbl_* params ──────────────────────────
  const lblFilters = useMemo(
    () => lblFiltersFromSearchParams(searchParams),
    [searchParams],
  );

  const setLblFilters = useCallback(
    (next: LabelsFilterState) => {
      setSearchParams(
        (prev) => lblFiltersToSearchParams(next, prev),
        { replace: true },
      );
    },
    [setSearchParams],
  );

  /** Handler for VerifyFilterBar onChange (SequenceFilterParams shape).
   *
   *  The bar collapses the page default ("unverified" here, via
   *  verificationDefault) to undefined, so undefined means "default"
   *  and any set value ("verified" / "all") is an explicit filter.
   *  Straight passthrough. */
  const handleFilterBarChange = useCallback(
    (fp: SequenceFilterParams) => {
      setLblFilters(fromFilterBarFilters(fp, lblFilters));
    },
    [lblFilters, setLblFilters],
  );

  // ── Local settings state (persisted to localStorage) ────────────────
  // Shared with the Files tab; see `labels-settings.ts`.
  const savedSettings = useMemo(() => readLabelsSettings(), []);

  const isLabelSort = (v: unknown): v is LabelSort =>
    v === "similarity" ||
    v === "sequences" ||
    v === "suggestions";

  // Default to sequence sort: it always produces a usable grid (similarity-
  // clustered sequences with embeddings, chronological without) and enables
  // the E->M keyboard flow, so a new user never hits the "needs
  // embeddings" card. A user's own choice persists and wins here; the
  // fallback also catches saved sorts that are no longer offered (older
  // builds had time / confidence modes here).
  const initialSort: LabelSort = isLabelSort(savedSettings.sort)
    ? savedSettings.sort
    : "sequences";
  const [lblSort, _setLblSort] = useState<LabelSort>(initialSort);
  const setLblSort = useCallback(
    (v: LabelSort) => {
      _setLblSort(v);
      persistLabelsSetting("sort", v);
    },
    [],
  );
  // Suggestions is a review you step into, not a way of sorting the grid
  // (see `FocusedViewBar`).
  const reviewingSuggestions = lblSort === "suggestions";

  const [tileSize, setTileSize] = useTileSize();
  const { wide, toggle: toggleWide } = useWideModeControls();

  // Verification filter is the bar's "Verified" select; default unverified.
  const verificationFilter: LabelsVerification =
    lblFilters.verification ?? "unverified";


  // Toolbar sheet/popover state (welcome popover only; keyboard and
  // settings are self-contained popovers anchored to their toolbar
  // icons, so they own their own open state).
  const [relabelOpen, setRelabelOpen] = useState(false);
  const [showWelcome, setShowWelcome] = useState(
    () => !localStorage.getItem("addaxai:labelsWelcomeDismissed")
  );
  const handleDismissWelcome = useCallback(() => {
    setShowWelcome(false);
    localStorage.setItem("addaxai:labelsWelcomeDismissed", "1");
  }, []);

  // Explicit sorting flag — avoids isPending getting stuck in Strict Mode
  const [isSorting, setIsSorting] = useState(false);
  // A "background" sort refreshes data after an in-grid action (verify /
  // relabel) and must NOT blank the grid. Every other sort (filter change,
  // sort switch, load more, try again) is blocking: it shows the loading
  // state, like a fresh load, so the reload is never silent.
  const [isBackgroundSort, setIsBackgroundSort] = useState(false);
  // Last sort error (e.g. the max-detections cap). Held so the grid
  // body can show an explicit, persistent error card instead of a
  // toast that fades and leaves a spinner spinning forever.
  const [sortError, setSortError] = useState<string | null>(null);

  // Re-embed state
  const [reEmbedJobId, setReEmbedJobId] = useState<string | null>(null);

  // Results
  const [sortResult, setSortResult] = useState<SortResponse | null>(null);
  // Sort mode that produced the current sortResult. The dividers prop
  // tracks this rather than lblSort so the brief window after a sort
  // switch — where the old result lingers until the new sort lands —
  // does not paint cohort dividers over similarity data (which would
  // collapse everything that shares (label, "", category) into a
  // single "(no label)" cohort).
  const [resultSort, setResultSort] = useState<LabelSort | null>(null);

  // Selection
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const selectionAnchorRef = useRef<string | null>(null);
  // Imperative handle to the grid so the "E" shortcut can scroll the
  // newly selected sequence into view.
  const cropGridRef = useRef<CropGridHandle>(null);
  // Detection to scroll to after the next render. The post-action advance
  // sets this instead of scrolling inline: the action removes the acted
  // cards, so scrolling has to wait until the grid has re-rendered with
  // the shorter list, or it lands on a stale offset. Consumed by the
  // effect below.
  const pendingScrollRef = useRef<string | null>(null);

  const clearSelection = useCallback(() => {
    setSelectedIds(new Set());
    selectionAnchorRef.current = null;
  }, []);

  // Notify the parent when the selection size changes (and once on
  // unmount, so it can restore a hidden step nav).
  useEffect(() => {
    onSelectionChange?.(selectedIds.size);
    return () => {
      onSelectionChange?.(0);
    };
  }, [selectedIds.size, onSelectionChange]);

  /** The animal whose frames the grid is showing, if one is open.
   *
   *  A card in this grid stands for a whole track, and a verdict on it
   *  reaches every box of the animal. Opening it swaps the grid for the
   *  frames behind that card, where a verdict acts on what is selected
   *  instead, so a track that followed two animals can be put right by
   *  relabelling the half that is wrong.
   *
   *  It replaces the list rather than nesting inside it. Nesting would
   *  put frames inside the sequence dividers' counts and Select links, tear
   *  a suggestion cohort in three, and sweep the open track into
   *  select-all, the E key and relabel-to-majority. The card itself is
   *  held, not just its id, because every frame borrows its context
   *  (sequence, site, deployment, capture time) to render.
   */
  const [openTrack, setOpenTrack] = useState<{
    trackId: string;
    card: DetectionSummary;
  } | null>(null);

  /** The crop whose look-alikes the grid is showing, if find similar is
   *  open (`lib/find-similar.ts`), and the slider's position there.
   *
   *  Like an opened track it replaces the list with one of its own.
   *  The two are never open together: find similar starts from the
   *  main grid only, and its cards carry no track badge. */
  const [similarToId, setSimilarToId] = useState<string | null>(null);
  const [similarCount, setSimilarCount] = useState(SIMILAR_COUNT_DEFAULT);

  /** The grid is showing a list of its own, not the sorted one: an
   *  animal's frames or the look-alikes of a crop. The sorted list
   *  waits behind it and catches up on the way out. */
  const ownList = openTrack !== null || similarToId !== null;

  // Detail sheet
  const [detailDetection, setDetailDetection] = useState<DetectionSummary | null>(null);

  // Label options for relabel
  const { options: labelOptions, isLoading: labelOptionsLoading } =
    useLabelOptions(classificationModelId, projectId);

  const { data: project } = useQuery({
    ...projectQueryOptions(projectId),
  });

  // The scope, sites and dates: what the suggestions pill, the review
  // and the look-alikes in the detail window all run inside. Debounced
  // like the sort, since each change starts the pill's neighbour vote.
  const scope = useMemo(() => scopeFilters(lblFilters), [lblFilters]);
  const scopeKey = useDebouncedValue(JSON.stringify(scope), FILTER_DEBOUNCE_MS);
  const settledScope = useMemo(() => JSON.parse(scopeKey) as typeof scope, [scopeKey]);

  // Site names for the review's bar, which names the scope while the
  // filter bar is hidden. The same query as the filter bar's, so cached.
  const showSites = project?.mode !== "folder_run";
  const { data: sites } = useQuery({
    queryKey: ["sites", projectId],
    queryFn: () => sitesApi.list(projectId),
    enabled: showSites,
  });
  const scopeWords = useMemo(() => {
    const names: Record<string, string> = {};
    for (const site of sites ?? []) names[site.id] = site.name;
    return scopeText(scope, names, showSites);
  }, [scope, sites, showSites]);

  // What the grid is currently showing at. The slider digs *down* below
  // the project's threshold rather than raising it, which is the backend's
  // `effective_floor`. The unprocessed-tail notice reads it; an opened
  // track does not, since it shows every frame of the animal.
  const detectionFloorValue = project?.counting_threshold ?? 0;
  const effectiveFloor = Math.min(
    detectionFloorValue,
    lblFilters.min_confidence ?? detectionFloorValue,
  );

  // The number-key slots, shared with the Files viewer.
  const { shortcutLabels, updateShortcutLabels } = useShortcutLabels(projectId);

  // Stats query — embedded-detection counts for the missing-embeddings
  // banner and the "no embeddings yet" empty state.
  const { data: stats } = useQuery({
    queryKey: ["labels-stats", projectId],
    queryFn: () => labelsApi.stats(projectId),
    enabled: !!projectId,
  });

  // Streaming progress reported by the subprocess (load → sort → neighbors).
  // Cleared whenever a new sort starts and when results land.
  const [progress, setProgress] = useState<LabelsProgressEvent | null>(
    null,
  );

  // Aborts the running sort. Only the latest sort can reach the grid, so a
  // new one cancels the one before it, and leaving the page cancels the
  // last. Closing the request is what makes the backend kill its
  // subprocess; without this an abandoned run kept its memory and CPU to
  // the end.
  const sortAbortRef = useRef<AbortController | null>(null);

  // Whether an action was taken while the running sort was at work. That
  // sort may have read the database before the action was written, so its
  // answer would bring a verified crop back as open (until v7.26.0 it did,
  // on large projects). Set by `noteAction`.
  const sortOvertakenRef = useRef(false);

  // Sort mutation — takes the sort mode as the mutation argument so
  // `onSuccess` can pin the resulting data to it. Otherwise a rapid
  // sort-mode flip would race the in-flight result against the latest
  // `lblSort` state and paint the wrong dividers on the response.
  const sortMutation = useMutation({
    mutationFn: (vars: { sort: LabelSort; background?: boolean }) => {
      sortAbortRef.current?.abort();
      const controller = new AbortController();
      sortAbortRef.current = controller;
      return labelsApi.sortStream(
        projectId,
        {
          filters: sortFilters(vars.sort, lblFilters),
          sort: vars.sort,
        },
        setProgress,
        controller.signal,
      );
    },
    onMutate: (vars) => {
      sortOvertakenRef.current = false;
      setIsSorting(true);
      setIsBackgroundSort(!!vars.background);
      setProgress(null);
      setSortError(null);
    },
    onSuccess: (data, vars) => {
      // The grid already shows what the action did, so leave it and sort
      // again. One sort runs at a time, and it lands once the user pauses.
      if (sortOvertakenRef.current) {
        sortMutation.mutate(vars);
        return;
      }
      setSortResult(data);
      setResultSort(vars.sort);
      clearSelection();
      setIsSorting(false);
      setProgress(null);
      setSortError(null);
    },
    onError: (err: Error) => {
      // A cancelled sort is not a failure: the sort that replaced it owns
      // the loading state, or the page is gone.
      if (err.name === "AbortError") return;
      setSortError(err.message);
      setIsSorting(false);
      setProgress(null);
    },
  });

  // Stable key for filter + sort comparison; drives auto re-sort. The
  // Verified filter is inside toLabelFilters, so switching it re-sorts
  // (the cap counts the current verified pool, server-side).
  const filtersKey = JSON.stringify(sortFilters(lblSort, lblFilters));
  const sortKey = `${filtersKey}|${lblSort}|${refreshSignal ?? 0}`;
  const lastSortKeyRef = useRef<string | null>(null);

  // Debounce the key so a slider drag (or any rapid filter change)
  // fires ONE sort after it settles, not a subprocess spawn per step.
  // Matches the Counts page's debounced filters. The handle, % readout,
  // chips, and URL all update live off the undebounced state.
  const debouncedSortKey = useDebouncedValue(sortKey, FILTER_DEBOUNCE_MS);

  // Cancel the running sort when the page closes. Forgetting the last key
  // makes a remount sort again rather than wait on the cancelled run
  // (React's StrictMode remounts every component once in development).
  // Declared before the auto-sort effect so a remount runs this first.
  useEffect(
    () => () => {
      sortAbortRef.current?.abort();
      lastSortKeyRef.current = null;
    },
    [],
  );

  // Auto-sort on mount and when filters or sort mode settle. It does not
  // wait for the embedding coverage (`stats`): on a large project that
  // count takes many seconds, and the sort needs none of it. A project
  // without embeddings gets an empty similarity sort back at once.
  useEffect(() => {
    if (debouncedSortKey !== lastSortKeyRef.current) {
      lastSortKeyRef.current = debouncedSortKey;
      sortMutation.mutate({ sort: lblSort });
    }
  }, [debouncedSortKey]); // eslint-disable-line react-hooks/exhaustive-deps

  // The frames behind the open card: every box of the track. Nothing
  // from the grid travels: the filters are hidden while a track is open
  // and do not change what is in it.
  const {
    data: openTrackData,
    isPending: openTrackPending,
    isError: openTrackFailed,
  } = useQuery({
    queryKey: ["track-detections", openTrack?.trackId],
    queryFn: ({ signal }) => tracksApi.detections(openTrack!.trackId, { signal }),
    enabled: !!openTrack,
  });

  const trackFrames = useMemo((): DetectionSummary[] => {
    if (!openTrack || !openTrackData) return [];
    return openTrackData.detections.map((row) =>
      trackFrameAsCard(row, openTrack.card),
    );
  }, [openTrack, openTrackData]);

  // The look-alikes of the example: unverified crops inside the scope,
  // most similar first. One search loads more than the slider can show,
  // so the cards that leave on a verdict are replaced from what is
  // loaded. Never stale and never kept: the app's defaults would start
  // the Python search again each time the window gets focus, and a list
  // kept after Back would show crops verified since as still open.
  const similarKey = useMemo(
    () => ["similar", projectId, similarToId, scope] as const,
    [projectId, similarToId, scope],
  );
  const {
    data: similarData,
    isPending: similarPending,
    isFetching: similarFetching,
    error: similarError,
  } = useQuery({
    queryKey: similarKey,
    queryFn: ({ signal }) =>
      labelsApi.search(
        projectId,
        {
          anchor_detection_id: similarToId!,
          filters: { ...scope, verified: false },
          limit: SIMILAR_FETCH_LIMIT,
        },
        signal,
      ),
    enabled: !!similarToId,
    staleTime: Infinity,
    gcTime: 0,
    retry: false,
  });

  const similarCards = useMemo(
    (): DetectionSummary[] =>
      similarToId && similarData
        ? similarOpen(similarData.anchor, similarData.results)
        : [],
    [similarToId, similarData],
  );

  // Search again when the open cards can no longer fill the slider's
  // count and more may lie beyond what was loaded. It cannot loop: a
  // search that comes back full holds more open cards than the slider's
  // maximum, and one that comes back short is never asked again.
  const similarLoadedResults = similarData?.results.length ?? 0;
  useEffect(() => {
    if (!similarToId || !similarData || similarFetching) return;
    if (similarNeedsRefill(similarCards.length, similarCount, similarLoadedResults)) {
      queryClient.invalidateQueries({ queryKey: similarKey });
    }
  }, [similarToId, similarData, similarFetching, similarCards.length, similarCount, similarLoadedResults, similarKey, queryClient]);

  // Flat detection list for selection model
  const allDetections = useMemo((): DetectionSummary[] => {
    // An open track replaces the list. Its frames are exempt from the
    // verified filter: you opened one animal to work through it, and
    // having half its frames vanish as you verify them would leave the
    // run half done with no way to see what you did.
    if (openTrack) return trackFrames;

    // Find similar replaces the list too, with its own selection: the
    // open look-alikes, cut at the slider's count.
    if (similarToId) return similarCards.slice(0, similarCount);

    let dets: DetectionSummary[] = sortResult?.detections ?? [];

    // Suggestions ran inside the scope alone (see `sortFilters`) and
    // return only unverified cohort members, so the Verified filter must
    // not apply here either: set to "Verified" it would empty the review.
    if (resultSort === "suggestions") return dets;

    if (verificationFilter === "unverified") {
      dets = dets.filter((d) => !d.verified);
    } else if (verificationFilter === "verified") {
      dets = dets.filter((d) => d.verified);
    }
    return dets;
  }, [sortResult, resultSort, verificationFilter, openTrack, trackFrames, similarToId, similarCards, similarCount]);

  // The grid's visual order, which is what a shift-click range is read
  // from. Also the input to `nextAfterActed`.
  const orderedDetectionIds = useMemo(
    () => allDetections.map((d) => d.detection_id),
    [allDetections],
  );

  // Unfiltered count to detect "all hidden by filters" vs "genuinely empty"
  const totalCount = useMemo(
    () => sortResult?.detections.length ?? 0,
    [sortResult],
  );

  // The subprocess caps a huge selection to the newest slice (a memory
  // guard); `total_matching` is the uncapped pool. When it exceeds what we
  // loaded, we show a notice and let the user reload.
  //
  // Compare against `total_loaded`, never `total_detections`. The
  // suggestions sort returns only cohort members, so `total_detections` is
  // a small subset of a pool that was never capped, and comparing it here
  // fired the notice on every suggestions run.
  const loadedCount = sortResult?.total_loaded ?? 0;
  const totalMatching = sortResult?.total_matching ?? 0;
  const isCapped = totalMatching > loadedCount;
  // The notices name the actual cap: similarity (cap 50k) and suggestions
  // (cap 100k) load embeddings, sequence sort renders detections (cap 50k).
  // Keyed off the sort that produced the current result, not the dropdown.
  const capNumbers = {
    loaded: formatNumber(loadedCount),
    total: formatNumber(totalMatching),
  };
  // Re-run the current sort. It's a reload, not pagination: the Verified
  // filter scopes the sort server-side, so once you've verified some crops
  // they drop out of the pool and the newest ones that didn't fit come in.
  const reload = useCallback(
    () => sortMutation.mutate({ sort: lblSort }),
    [sortMutation, lblSort],
  );

  // Latest grid order, read by advanceSelectionAfter so it can stay stable.
  const allDetectionsRef = useRef<DetectionSummary[]>(allDetections);
  allDetectionsRef.current = allDetections;

  // After an action consumes the current selection, advance to the next card
  // where you were — the one that slides into the freed slot — instead of
  // clearing, so repeated verify / relabel / etc. need no mouse re-click. This
  // only moves the highlight; it never acts on the new card. Reads the
  // pre-action order (state updates are async) and never picks an acted card,
  // so the chosen one survives the strip / verified-filter. Selecting on the
  // tail falls back to the card just before the acted block.
  const advanceSelectionAfter = useCallback(
    (actedIds: string[]) => {
      const order = allDetectionsRef.current.map((d) => d.detection_id);
      const next = nextAfterActed(order, actedIds);
      if (next === null) {
        clearSelection();
        return;
      }
      selectionAnchorRef.current = next;
      setSelectedIds(new Set([next]));
      // Keep the advanced card in view so a keyboard-only pass never
      // needs the mouse. Deferred to the post-render effect because the
      // acted cards are being removed this same tick; "auto" then only
      // scrolls when it would otherwise be off-screen.
      pendingScrollRef.current = next;
    },
    [clearSelection],
  );

  // Runs the queued advance-scroll after the grid has re-rendered with the
  // post-action rows. Child (grid) effects run before this parent effect,
  // so the virtualizer has re-measured and the target offset is correct.
  useEffect(() => {
    const id = pendingScrollRef.current;
    if (id == null) return;
    pendingScrollRef.current = null;
    cropGridRef.current?.scrollToDetection(id, "auto");
  });

  // Click / shift-range / cmd-toggle live in `grid-selection.ts`, shared
  // with the Files grid so the two feel identical.
  const handleSelect = useCallback(
    (detectionId: string, e: React.MouseEvent) => {
      setSelectedIds((prev) => {
        const result = selectOnClick(
          orderedDetectionIds,
          selectionAnchorRef.current,
          detectionId,
          e,
          prev,
        );
        selectionAnchorRef.current = result.anchor;
        return result.ids;
      });
    },
    [orderedDetectionIds]
  );

  /** Open a card's track, or come back out of one.
   *
   *  Both clear the selection: the ids on either side of the swap belong
   *  to different sets of cards, and carrying a selection across would
   *  leave keys acting on cards no longer on screen.
   */
  /** Whether a verdict should spread to the whole track it lands on.
   *
   *  True everywhere except inside an opened track, where the person is
   *  judging frames rather than the animal. Held in a ref so the seven
   *  action callbacks below do not each need `openTrack` in their
   *  dependency array; it is assigned during render, so it cannot be
   *  stale by the time a key is pressed. */
  const expandTracksRef = useRef(true);
  expandTracksRef.current = openTrack === null;

  // `handleActionComplete` is declared further down and reads `openTrack`,
  // so closing reaches it through a ref rather than reordering the file.
  const handleActionCompleteRef = useRef<((kind: DetectionActionKind) => void) | null>(null);

  // An action among the look-alikes does not re-sort the list behind
  // them. This remembers that one is owed, so Back runs it, and Back after
  // only looking runs nothing: on a large project a re-sort is most of a
  // minute of work.
  const similarSortOwedRef = useRef(false);

  /** Every action on detections passes here, whatever it came from: a key,
   *  the bar, the detail view, a cohort or undo.
   *
   *  Among the look-alikes it notes that the list behind them is behind.
   *  That takes an action that can bring in a crop the list does not hold:
   *  a new label under a label filter, or a verify under "Verified". A
   *  verify under the other filters only marks or hides what is there. */
  const noteAction = useCallback(
    (kind: DetectionActionKind) => {
      sortOvertakenRef.current = true;
      if (similarToId && (kind === "change" || verificationFilter === "verified")) {
        similarSortOwedRef.current = true;
      }
    },
    [similarToId, verificationFilter],
  );

  const openTrackFrames = useCallback(
    (card: DetectionSummary) => {
      if (!card.track_id) return;
      clearSelection();
      setOpenTrack({ trackId: card.track_id, card });
    },
    [clearSelection],
  );

  const closeTrackFrames = useCallback(() => {
    clearSelection();
    setOpenTrack(null);
    // Actions inside the track skipped the background re-sort, so the
    // sorted list and the progress counts are behind by however much was
    // done in there. Catch up once, on the way out. The re-sort is asked
    // for by name: `handleActionComplete` was made while the track was
    // open, so it still skips its own (until 2026-11-11 that left the
    // catch-up out altogether, and a card undone from inside another
    // track kept its check mark). It comes last, because
    // `handleActionComplete` marks a running sort as overtaken.
    handleActionCompleteRef.current?.("change");
    sortMutation.mutate({ sort: lblSort, background: true });
  }, [clearSelection, lblSort]); // eslint-disable-line react-hooks/exhaustive-deps

  /** Step into the look-alikes of a card, or come back out. As with a
   *  track, both clear the selection, and coming out catches the sorted
   *  list up with what was done inside. A track always catches up; here
   *  it is only done when an action asked for it. */
  const openSimilar = useCallback(
    (card: DetectionSummary) => {
      clearSelection();
      setDetailDetection(null);
      setSimilarCount(SIMILAR_COUNT_DEFAULT);
      setSimilarToId(card.detection_id);
    },
    [clearSelection],
  );

  const closeSimilar = useCallback(() => {
    clearSelection();
    setSimilarToId(null);
    // Only the re-sort is left to catch up: the counts and the other
    // queries were refreshed as each action was taken.
    if (similarSortOwedRef.current) {
      similarSortOwedRef.current = false;
      sortMutation.mutate({ sort: lblSort, background: true });
    }
  }, [clearSelection, lblSort]); // eslint-disable-line react-hooks/exhaustive-deps

  // Moving the slider clears the selection: a card the cut just took
  // off the screen must not stay selected for the next key press.
  const changeSimilarCount = useCallback(
    (count: number) => {
      clearSelection();
      setSimilarCount(count);
    },
    [clearSelection],
  );

  // The large view navigates a list pinned when it opens. The grid list
  // drops a crop the moment it is verified (default filter "Unverified",
  // applied server-side on the refetch), so navigating the live list made
  // "previous" skip the crop just verified and never return to the other
  // animal in the same photo (Grant Hiebert, 2026-08-25). The pin holds the
  // crops themselves, patched by every action below, so they stay
  // reachable and current until the view closes.
  const detailNavRef = useRef<{
    ids: string[];
    byId: Map<string, DetectionSummary>;
  } | null>(null);

  // A refetched grid row (canonical names after a relabel) wins over the
  // pinned copy; a crop the refetch no longer returns keeps its pinned,
  // patched copy.
  const detailNavList = useMemo((): DetectionSummary[] => {
    const pinned = detailNavRef.current;
    if (!detailDetection || !pinned) return [];
    const live = new Map(
      (sortResult?.detections ?? []).map((d) => [d.detection_id, d]),
    );
    return pinned.ids.flatMap((id) => {
      const d = live.get(id) ?? pinned.byId.get(id);
      return d ? [d] : [];
    });
  }, [detailDetection, sortResult]);

  const handleCardClick = useCallback((detection: DetectionSummary) => {
    const grid = allDetectionsRef.current;
    detailNavRef.current = {
      ids: grid.map((d) => d.detection_id),
      byId: new Map(grid.map((d) => [d.detection_id, d])),
    };
    setDetailDetection(detection);
  }, []);

  const handleActionComplete = useCallback((kind: DetectionActionKind) => {
    noteAction(kind);
    // A look-alike search that is still running read the database before
    // this verdict was written, so its answer would bring the acted cards
    // back as open. Start it again. A search that has finished is left
    // alone: the cards are patched in place and refilled when they run out.
    if (similarToId) {
      queryClient.invalidateQueries({ queryKey: similarKey, fetchStatus: "fetching" });
    }
    // A verify only flips verified flags. The grid already shows that
    // (`onVerify` patched it), so the order stays as the user saw it and
    // the counts follow once the clicks stop. Re-sorting here cost a full
    // pass over the project per verify. The photo and an open track still
    // redraw their verified look from their own queries.
    if (kind === "verify") {
      invalidateAfterVerify(queryClient, projectId, verificationFilter !== "all");
      queryClient.invalidateQueries({ queryKey: ["file"] });
      queryClient.invalidateQueries({ queryKey: ["track-detections"] });
      return;
    }
    // Re-run the current sort to refresh data. Background: this fires after
    // an in-grid relabel, so it must reconcile without blanking the
    // grid the user is working in. Skipped while the grid shows a list of
    // its own (a track's frames, a crop's look-alikes), not the sorted
    // list: re-sorting would be work nobody can see. Closing runs it once.
    if (!ownList) sortMutation.mutate({ sort: lblSort, background: true });
    invalidateLabelQueries(queryClient);
    // Cohort counts feed the toolbar pill; any relabel / verify path
    // can change which detections still belong in a cohort. Invalidate
    // here so the pill catches up after every bulk action, not just
    // the divider's Accept button.
    queryClient.invalidateQueries({ queryKey: ["cohorts", projectId] });
    // Cascade to the Media / Sequences views (File.verified rollup) and the
    // verified-progress pill, whose key the sequences prefix does not reach
    // (see applyDetectionAction). Undoing a track's verdict lands here, not
    // in the patch path: its snapshot holds frames the grid does not show.
    queryClient.invalidateQueries({ queryKey: ["sequences"] });
    queryClient.invalidateQueries({ queryKey: ["labels-progress", projectId] });
    // The large view draws its box and pill from the file query; without
    // this, stepping back onto a relabelled crop showed the old label on
    // the photo next to the new one on the button.
    queryClient.invalidateQueries({ queryKey: ["file"] });
    // An opened track's frames have their own query, and this is the only
    // refresh they get: an undo that reaches past the frames on screen (a
    // card verdict made before the track was opened) lands here.
    queryClient.invalidateQueries({ queryKey: ["track-detections"] });
  }, [lblSort, queryClient, projectId, ownList, similarToId, similarKey, verificationFilter, noteAction]); // eslint-disable-line react-hooks/exhaustive-deps

  handleActionCompleteRef.current = handleActionComplete;

  /** Re-embed (Embed now / Process now) finished: the grid renders from
   *  the sort mutation, so query invalidation alone can't show the newly
   *  embedded detections. Refresh the project's queries (the embedding
   *  coverage and the unprocessed-tail count among them), then re-run
   *  the sort so the new crops appear without a hard refresh. */
  const handleReEmbedComplete = useCallback(() => {
    invalidateProjectData(queryClient, projectId);
    sortMutation.mutate({ sort: lblSort });
  }, [lblSort, queryClient, projectId]); // eslint-disable-line react-hooks/exhaustive-deps

  /** Patch detections in local state without refetching. Functional
   *  updates throughout: most callers run after an await, when the
   *  `sortResult` they closed over may already be stale. */
  const patchLocalDetections = useCallback(
    (patchFn: (d: DetectionSummary) => DetectionSummary) => {
      // An open track's frames are not in `sortResult`; they come from
      // the track query. Patch that cache instead, or a verdict inside
      // a track would land on the server and show nothing until the
      // grid was rebuilt from scratch. The key must be the query's own
      // (above): a stale third element wrote a cache entry nothing read,
      // so a verified frame kept its old look until the track reopened.
      if (openTrack) {
        queryClient.setQueryData<TrackDetectionsResponse>(
          ["track-detections", openTrack.trackId],
          (prev) =>
            prev
              ? {
                  ...prev,
                  detections: prev.detections.map((row) => {
                    // The patch speaks DetectionSummary; the cache holds
                    // rows. Round-trip through the card shape so one
                    // patch function serves both.
                    const patched = patchFn(trackFrameAsCard(row, openTrack.card));
                    return {
                      ...row,
                      label: patched.label,
                      label_taxonomy_id: patched.label_taxonomy_id,
                      label_confidence: patched.label_confidence,
                      common_name: patched.common_name,
                      scientific_name: patched.scientific_name,
                      category: patched.category,
                      verified: patched.verified,
                      classification_method: patched.classification_method,
                    };
                  }),
                }
              : prev,
        );
      }
      // The look-alikes have their own query as well: the example and
      // the ranked results.
      if (similarToId) {
        queryClient.setQueryData<SearchResponse>(similarKey, (prev) =>
          prev
            ? {
                ...prev,
                anchor: patchFn(prev.anchor),
                results: prev.results.map(patchFn),
              }
            : prev,
        );
      }
      setSortResult((prev) =>
        prev ? { ...prev, detections: prev.detections.map(patchFn) } : prev,
      );
      const pinned = detailNavRef.current;
      if (pinned) {
        for (const [id, d] of pinned.byId) pinned.byId.set(id, patchFn(d));
      }
      // Keep the detail modal in sync
      setDetailDetection((prev) => (prev ? patchFn(prev) : prev));
    },
    [openTrack, similarToId, similarKey, queryClient]
  );

  /** Apply a single-card or bulk action to local state.
   *
   *  In similarity / metadata sorts, the affected detections stay
   *  visible with their new fields (patch in place).
   *
   *  In suggestions mode, the affected detections have been reviewed
   *  and leave the grid. Mutating in place would change CropGrid's
   *  cohortKey (label + neighbor_top_label + category) for that
   *  detection, tear it out of its cohort row, and leave a phantom
   *  singleton inside an otherwise-intact cohort. Strip the ids
   *  instead, matching what the cohort divider's Accept button does.
   *
   *  Also refreshes what the action moved, whichever path it came from,
   *  through the helper the Files tab uses too
   *  (`invalidateAfterDetectionAction`), so neither tab can go stale.
   */
  const applyDetectionAction = useCallback(
    (
      ids: string[],
      patch: (d: DetectionSummary) => DetectionSummary,
      kind: DetectionActionKind,
    ) => {
      noteAction(kind);
      const idSet = new Set(ids);
      // The strip-from-the-grid branch is about cohorts, and an open
      // track has none: its cards are one animal's frames and they stay
      // put while you work through them.
      if (lblSort === "suggestions" && !openTrack) {
        setSortResult((prev) =>
          prev
            ? {
                ...prev,
                detections: prev.detections.filter(
                  (d) => !idSet.has(d.detection_id),
                ),
              }
            : prev,
        );
        setDetailDetection((prev) =>
          prev && idSet.has(prev.detection_id) ? null : prev,
        );
      } else {
        patchLocalDetections((d) =>
          idSet.has(d.detection_id) ? patch(d) : d,
        );
      }
      invalidateAfterDetectionAction(queryClient, projectId, kind, verificationFilter !== "all");
    },
    [lblSort, noteAction, openTrack, patchLocalDetections, projectId, queryClient, verificationFilter],
  );

  // Undo: one history for this tab and its detail view. Every action
  // pushes the before-state the server returned with it, and undo writes
  // that back (`useUndoStack`), so a crop returns to exactly what it
  // was: label and verified flag, whoever set them.
  const undo = useUndoStack(({ detections }) => {
    // A restored crop the grid no longer holds cannot be patched in: the
    // suggestions sort strips acted crops, and the detail view re-sorts
    // after each action. Refresh the grid instead, as after any action.
    // "The grid" is the opened track's frames or the loaded look-alikes
    // while one of those is open: they are what the patch path writes to
    // then (`patchLocalDetections`).
    const held = openTrack
      ? trackFrames
      : similarToId && similarData
        ? [similarData.anchor, ...similarData.results]
        : (sortResult?.detections ?? []);
    const loaded = new Set(held.map((d) => d.detection_id));
    if (detections.some((r) => !loaded.has(r.id))) {
      handleActionComplete("change");
      // The look-alikes are a search of their own, and a crop it was
      // run without can only come back by running it again. This is the
      // undo after the list refilled: the acted crops left the loaded
      // list with the search that replaced them.
      if (similarToId) queryClient.invalidateQueries({ queryKey: similarKey });
      return;
    }
    const byId = new Map(detections.map((r) => [r.id, r]));
    const ids = Array.from(byId.keys());
    applyDetectionAction(ids, (d) => {
      const r = byId.get(d.detection_id);
      if (!r) return d;
      return {
        ...d,
        label: r.label,
        category: r.category,
        label_confidence: r.label_confidence,
        label_taxonomy_id: r.label_taxonomy_id,
        scientific_name: r.scientific_name,
        common_name: r.common_name,
        classification_method: r.classification_method,
        verified: r.verified,
        neighbor_top_label: null,
        neighbor_top_scientific_name: null,
      };
    }, "change");
    // Bring the restored crops back into view so the user can re-act.
    // No success toast: the crops changing back is the confirmation, and
    // the verify workflow is toast-fatigued already.
    setSelectedIds(new Set(ids));
  });

  // The optimistic patch plus the undo entry: every action goes through
  // this with the `before` its API call answered.
  const applyUndoableAction = useCallback(
    (
      ids: string[],
      patch: (d: DetectionSummary) => DetectionSummary,
      before: UndoSnapshot,
      kind: DetectionActionKind,
    ) => {
      applyDetectionAction(ids, patch, kind);
      undo.push(before);
    },
    [applyDetectionAction, undo],
  );

  const handleBulkRelabel = useCallback(
    (
      ids: string[],
      label: string | null,
      category: string | undefined,
      displayName: string,
      before: UndoSnapshot,
    ) => {
      applyUndoableAction(ids, (d) => ({
        ...d,
        label,
        // The server decides a species' class; only a picked class moves it.
        ...(category ? { category } : {}),
        // Set BOTH names: the display prefers common_name, so leaving the
        // old one in place would keep showing the previous label until a
        // refetch.
        common_name: displayName,
        scientific_name: displayName,
        label_taxonomy_id: null,
        neighbor_top_label: null,
        neighbor_top_scientific_name: null,
        verified: true,
      }), before, "change");
      advanceSelectionAfter(ids);
    },
    [applyUndoableAction, advanceSelectionAfter]
  );

  // Bulk-relabel a cohort straight from the divider button — no
  // confirm modal. The cohort header already shows the count, the
  // current label, the suggested label, and a tooltip spells out the
  // "+ verify" consequence on hover; a second prompt was just
  // restating the same information.
  //
  // Optimistically strips the relabelled detections from the local
  // sortResult (so the cohort card vanishes immediately) and
  // invalidates the cohort and label caches so the toolbar pill's
  // count catches up.
  const relabelCohort = useCallback(
    async (cohort: CohortItem) => {
      try {
        const { before } = await detectionsApi.bulkRelabel(
          cohort.detection_ids,
          cohort.suggested_label,
          cohort.category ?? undefined,
        );
        // Undoable like every other relabel: Cmd+Z puts the whole
        // cohort back as it was.
        undo.push(before);
        noteAction("change");
        const idSet = new Set(cohort.detection_ids);
        setSortResult((prev) =>
          prev
            ? {
                ...prev,
                detections: prev.detections.filter(
                  (d) => !idSet.has(d.detection_id),
                ),
              }
            : prev,
        );
        invalidateAfterDetectionAction(
          queryClient, projectId, "change", verificationFilter !== "all",
        );
        toast.success(
          t("labels.toast.relabelled", {
            count: cohort.count,
            name: resolveSpeciesName({
              common_name: cohort.suggested_common_name,
              scientific_name: cohort.suggested_scientific_name,
              label: cohort.suggested_label,
            }),
            defaultValue_one: "Relabelled {{count}} label to {{name}}.",
            defaultValue_other: "Relabelled {{count}} labels to {{name}}.",
          }),
        );
      } catch (err) {
        toast.error(err instanceof Error ? err.message : t("labels.toast.relabelFailed", "Relabel failed"));
      }
    },
    [noteAction, projectId, queryClient, undo, verificationFilter],
  );

  // Dismiss a whole cohort straight from the divider button — no confirm
  // modal, mirroring relabelCohort. Dismiss is non-destructive: it sets
  // `suggestion_dismissed` so the cohort stops appearing in suggestions,
  // but leaves every crop's label and verified state untouched. The crops
  // remain in the normal sorts for later relabelling.
  //
  // Optimistically strips the dismissed detections from the local
  // sortResult (so the cohort card vanishes immediately) and invalidates
  // the cohorts query so the toolbar pill's count catches up. Only the
  // cohorts cache is touched — nothing about labels or verification
  // changed. A toast offers Undo, which clears the flag again.
  const dismissCohort = useCallback(
    async (cohort: CohortItem) => {
      try {
        await detectionsApi.bulkDismiss(cohort.detection_ids, true);
        noteAction("change");
        const idSet = new Set(cohort.detection_ids);
        setSortResult((prev) =>
          prev
            ? {
                ...prev,
                detections: prev.detections.filter(
                  (d) => !idSet.has(d.detection_id),
                ),
              }
            : prev,
        );
        queryClient.invalidateQueries({ queryKey: ["cohorts", projectId] });
        toast.success(
          t("labels.toast.dismissed", {
            count: cohort.count,
            defaultValue_one: "Dismissed {{count}} suggestion.",
            defaultValue_other: "Dismissed {{count}} suggestions.",
          }),
          {
            action: {
              label: t("labels.bulk.undo", "Undo"),
              onClick: () => {
                detectionsApi
                  .bulkDismiss(cohort.detection_ids, false)
                  .then(() => {
                    queryClient.invalidateQueries({
                      queryKey: ["cohorts", projectId],
                    });
                  })
                  .catch((err: Error) => toast.error(err.message));
              },
            },
          },
        );
      } catch (err) {
        toast.error(err instanceof Error ? err.message : t("labels.toast.dismissFailed", "Dismiss failed"));
      }
    },
    [noteAction, projectId, queryClient],
  );

  // The sort the user was on before entering suggestions. Exiting
  // returns them there instead of always dropping them into similarity,
  // which they may not use (e.g. they came from "By sequence").
  const preSuggestionsSortRef = useRef<LabelSort>("similarity");
  const exitSuggestionsMode = useCallback(
    () => setLblSort(preSuggestionsSortRef.current),
    [setLblSort],
  );

  // Patch-only: the BulkActionBar already ran the API call and hands
  // over its `before`. The keyboard variant below owns the call.
  const handleBulkMarkFalse = useCallback(
    (ids: string[], before: UndoSnapshot) => {
      applyUndoableAction(ids, (d) => ({
        ...d,
        /* eslint-disable i18next/no-literal-string -- a stored label */
        label: "false detection",
        common_name: "False detection",
        scientific_name: "False detection",
        /* eslint-enable i18next/no-literal-string */
        label_taxonomy_id: null,
        neighbor_top_label: null,
        neighbor_top_scientific_name: null,
        verified: true,
      }), before, "change");
      advanceSelectionAfter(ids);
    },
    [applyUndoableAction, advanceSelectionAfter]
  );

  const handleMarkFalse = useCallback(
    (ids: string[]) => {
      detectionsApi
        // eslint-disable-next-line i18next/no-literal-string -- a stored label
        .bulkRelabel(ids, "false detection", undefined, expandTracksRef.current)
        .then((r) => handleBulkMarkFalse(ids, r.before))
        .catch((err: Error) => toast.error(err.message));
    },
    [handleBulkMarkFalse]
  );

  // "Unknown" mirrors mark-false but the label is a real observation
  // (kept in counts/exports) and the category is left untouched. The
  // server auto-creates the "unknown" custom taxonomy row and resolves
  // both names to "Unknown"; the optimistic patch pre-fills them so the
  // tile updates immediately.
  const handleBulkMarkUnknown = useCallback(
    (ids: string[], before: UndoSnapshot) => {
      applyUndoableAction(ids, (d) => ({
        ...d,
        /* eslint-disable i18next/no-literal-string -- a stored label */
        label: "unknown",
        common_name: "Unknown",
        scientific_name: "Unknown",
        /* eslint-enable i18next/no-literal-string */
        label_taxonomy_id: null,
        neighbor_top_label: null,
        neighbor_top_scientific_name: null,
        verified: true,
      }), before, "change");
      advanceSelectionAfter(ids);
    },
    [applyUndoableAction, advanceSelectionAfter]
  );

  const handleMarkUnknown = useCallback(
    (ids: string[]) => {
      detectionsApi
        .bulkRelabel(ids, "unknown", undefined, expandTracksRef.current)
        .then((r) => handleBulkMarkUnknown(ids, r.before))
        .catch((err: Error) => toast.error(err.message));
    },
    [handleBulkMarkUnknown]
  );

  const handleBulkVerify = useCallback(
    (ids: string[], before: UndoSnapshot) => {
      applyUndoableAction(ids, (d) => ({ ...d, verified: true }), before, "verify");
      advanceSelectionAfter(ids);
    },
    [applyUndoableAction, advanceSelectionAfter]
  );

  // Unverify takes the verified mark off and nothing else. The crops
  // leave a "Verified" view the same way verified ones leave the
  // default view, so the selection advances the same way.
  const handleBulkUnverify = useCallback(
    (ids: string[], before: UndoSnapshot) => {
      applyUndoableAction(ids, (d) => ({ ...d, verified: false }), before, "verify");
      advanceSelectionAfter(ids);
    },
    [applyUndoableAction, advanceSelectionAfter]
  );

  // The Unverify button only shows when it has something to do.
  const selectionHasVerified = useMemo(
    () => allDetections.some((d) => selectedIds.has(d.detection_id) && d.verified),
    [allDetections, selectedIds],
  );

  /** Relabel the selection to its most common label and verify.
   *
   *  Useful pattern in similarity-sorted grids: a long run of one
   *  species (e.g. 200 turkeys) is interrupted by a few stragglers
   *  predicted at the broader rank (e.g. "Aves"). Plain Verify keeps
   *  the stragglers wrong; the relabel picker is one tap too many for
   *  a self-evident majority. This snaps everyone to the mode in one
   *  click / keystroke and verifies.
   *
   *  Ties: first label encountered wins (deterministic given grid
   *  iteration order). No-ops with a toast if nothing in the selection
   *  carries a label.
   */
  const handleMatchMajority = useCallback(
    (ids: string[]) => {
      if (ids.length === 0) return;
      const idSet = new Set(ids);
      const mode = selectionMajority(allDetections, idSet);
      if (!mode) {
        toast.info(t("labels.toast.noLabels", "No labels in selection to apply"));
        return;
      }
      const { label: modeLabel, category: modeCategory } = mode;
      detectionsApi
        .bulkRelabel(ids, modeLabel, modeCategory, expandTracksRef.current)
        .then((r) => {
          applyUndoableAction(ids, (d) => ({
            ...d,
            label: modeLabel,
            category: modeCategory,
            common_name: mode.common_name,
            scientific_name: mode.scientific_name,
            label_taxonomy_id: null,
            neighbor_top_label: null,
            neighbor_top_scientific_name: null,
            verified: true,
          }), r.before, "change");
          advanceSelectionAfter(ids);
          // No success toast: this fires on every E->M in a run of
          // hundreds of sequences. The grid updating (crops verified /
          // relabelled) is the confirmation; errors still toast.
        })
        .catch((err: Error) => toast.error(err.message));
    },
    [allDetections, applyUndoableAction, advanceSelectionAfter],
  );

  // Keyboard shortcuts
  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      // Keys inside a popover (the toolbar's sliders and toggles)
      // belong to the popover: without this, keys on a focused slider
      // also fired grid shortcuts.
      if (
        e.target instanceof HTMLElement &&
        e.target.closest("[data-radix-popper-content-wrapper]")
      ) {
        return;
      }

      // Undo: Cmd+Z on macOS, Ctrl+Z on Windows/Linux (the standard
      // everywhere). Shift is excluded to leave room for a future redo.
      if (
        (e.metaKey || e.ctrlKey) &&
        !e.shiftKey &&
        (e.key === "z" || e.key === "Z")
      ) {
        e.preventDefault();
        undo.undo();
        return;
      }

      if (e.key === "Escape") {
        // A dialog that took this Escape has already closed on it:
        // Radix dismisses its top layer and calls preventDefault
        // first. The input guard above does not cover it: a click on a
        // non-focusable spot in the species picker leaves focus on the
        // picker's own div, and Escape then closed the picker and the
        // crop view under it in one press.
        if (e.defaultPrevented) return;
        if (detailDetection) {
          setDetailDetection(null);
        } else if (selectedIds.size > 0) {
          clearSelection();
        } else if (openTrack) {
          closeTrackFrames();
        } else if (similarToId) {
          closeSimilar();
        } else if (reviewingSuggestions) {
          // One level at a time: frames opened from a suggestion close
          // back to the review first, the review on the next press.
          exitSuggestionsMode();
        }
        return;
      }

      // Skip grid shortcuts when detail sheet is open (sheet handles its own keys)
      if (detailDetection) return;

      if (e.key === "Enter" && selectedIds.size > 0) {
        e.preventDefault();
        // Verify selected
        const ids = Array.from(selectedIds);
        detectionsApi
          .bulkVerify(ids, true, expandTracksRef.current)
          .then((r) => handleBulkVerify(ids, r.before))
          .catch((err: Error) => toast.error(err.message));
        return;
      }

      if ((e.key === "r" || e.key === "R") && !e.ctrlKey && !e.metaKey && selectedIds.size > 0) {
        e.preventDefault();
        setRelabelOpen((prev) => !prev);
        return;
      }

      // Backspace/Delete alias X: pressing delete on a selected box is
      // everyone's first guess, and mark false is how the app says it.
      if (
        (e.key === "x" || e.key === "X" || e.key === "Backspace" || e.key === "Delete") &&
        !e.ctrlKey && !e.metaKey && selectedIds.size > 0
      ) {
        e.preventDefault();
        handleMarkFalse(Array.from(selectedIds));
        return;
      }

      if ((e.key === "u" || e.key === "U") && !e.ctrlKey && !e.metaKey && selectedIds.size > 0) {
        e.preventDefault();
        handleMarkUnknown(Array.from(selectedIds));
        return;
      }

      if ((e.key === "m" || e.key === "M") && !e.ctrlKey && !e.metaKey && selectedIds.size > 0) {
        e.preventDefault();
        handleMatchMajority(Array.from(selectedIds));
        return;
      }

      // "T" opens the selected animal's frames, the keyboard twin of the
      // chip on its card. One card only: the frames view is one animal.
      if ((e.key === "t" || e.key === "T") && !e.ctrlKey && !e.metaKey && !ownList && selectedIds.size === 1) {
        const [id] = selectedIds;
        const card = allDetections.find((d) => d.detection_id === id);
        if (card && (card.track_frames ?? 0) > 1) {
          e.preventDefault();
          openTrackFrames(card);
        }
        return;
      }

      // "E" selects the first sequence that still needs work, so the bulk
      // shortcuts above (Enter, M, R, X, number keys) can act on the whole sequence.
      // Only meaningful in "By sequence" sort, where each sequence's crops are
      // contiguous; a no-op in other sorts, and where the grid shows a
      // list of its own. An open track's cards are one animal's frames
      // from a single sequence, so "the next sequence that needs checking"
      // would select all of them and mean nothing; look-alikes are ranked
      // by similarity, with their sequences scattered.
      if (
        (e.key === "e" || e.key === "E") &&
        !e.ctrlKey &&
        !e.metaKey &&
        !ownList &&
        resultSort === "sequences"
      ) {
        e.preventDefault();
        const ids = firstUnverifiedSequenceDetectionIds(allDetections);
        if (ids.length > 0) {
          setSelectedIds(new Set(ids));
          // Bring the newly selected sequence into view (it is usually
          // below the fold after verifying the ones above it).
          cropGridRef.current?.scrollToDetection(ids[0]);
        }
        return;
      }

      if (e.key === "a" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        // Select all visible
        const allIds = new Set(allDetections.map((d) => d.detection_id));
        setSelectedIds(allIds);
        return;
      }

      if (shortcutSlotFromKey(e) !== null) {
        const slot = shortcutSlotFromKey(e)!;
        const label = shortcutLabels[slot];
        if (!label || selectedIds.size === 0) return;
        e.preventDefault();
        const ids = Array.from(selectedIds);
        detectionsApi
          .bulkRelabel(ids, label.label, label.category, expandTracksRef.current)
          .then((r) => {
            applyUndoableAction(ids, (d) => ({
              ...d,
              label: label.label ?? label.category ?? null,
              ...(label.category ? { category: label.category } : {}),
              common_name: label.displayName,
              scientific_name: label.displayName,
              label_taxonomy_id: null,
              neighbor_top_label: null,
              neighbor_top_scientific_name: null,
              verified: true,
            }), r.before, "change");
            advanceSelectionAfter(ids);
          })
          .catch((err: Error) => toast.error(err.message));
      }
    }

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [selectedIds, detailDetection, allDetections, resultSort, openTrack, ownList, similarToId, closeSimilar, handleActionComplete, shortcutLabels, applyUndoableAction, handleMarkFalse, handleMarkUnknown, handleMatchMajority, handleBulkVerify, advanceSelectionAfter, undo, openTrackFrames, closeTrackFrames, reviewingSuggestions, exitSuggestionsMode, clearSelection]);

  // Click outside grid to deselect
  useEffect(() => {
    if (selectedIds.size === 0) return;
    function handleClick(e: MouseEvent) {
      // A modal layer is open, so nothing behind it is a grid background
      // click. Its overlay is not part of the grid, and a drag that
      // starts inside the dialog and ends on the overlay fires `click`
      // on their common ancestor, which is <body>. Both reached
      // clearSelection below, which unmounts the BulkActionBar and the
      // add-custom-label slideout living inside it: the sheet vanished
      // mid-edit with no exit animation and no onOpenChange. Selecting
      // text right to left in the sheet hit this constantly, because
      // the sheet's left edge is the only boundary a drag can cross and
      // it sits ~25px from the fields.
      // eslint-disable-next-line i18next/no-literal-string -- a selector
      if (document.querySelector("[role='dialog'],[role='alertdialog']")) return;
      const el = e.target as HTMLElement;
      if (el.closest("[data-crop-card], button, a, input, select, [role='menu'], [role='dialog'], [data-radix-popper-content-wrapper]")) return;
      clearSelection();
    }
    document.addEventListener("click", handleClick);
    return () => document.removeEventListener("click", handleClick);
  }, [selectedIds.size > 0]); // eslint-disable-line react-hooks/exhaustive-deps

  // Verified-detections progress for the toolbar pill.
  // Progress over the whole dataset (unfiltered project stats), not the
  // currently-loaded / filtered detections, so a narrowed view does
  // not read as 100% verified. Same source as the Sequences and Media
  // pills, so all three views report the same number.
  // Counted in labels, shared with the Files tab. The two tabs show
  // different units but are one job, and a bar that jumped when you
  // switched tabs would suggest otherwise.
  const pageProgress = useLabelsProgress(projectId, lblFilters);

  // Majority label of the current selection, shown on the Match-majority
  // button so the action is previewable ("Set to Corvus") instead
  // of a blind relabel. Null when the selection carries no labels — the
  // button hides in that case.
  const majorityLabel = useMemo(() => {
    if (selectedIds.size === 0) return null;
    const mode = selectionMajority(allDetections, selectedIds);
    return mode ? resolveSpeciesName(mode) : null;
  }, [selectedIds, allDetections]);

  const hasResults = sortResult !== null;
  // Show the loading view when a sort is running AND we have nothing
  // Show the loading state (no grid, just the progress bar) for every
  // blocking sort — first load, sort switch, filter change, load more,
  // try again — so a reload is never silent. Only a background sort (the
  // post-action reconcile in handleActionComplete) keeps the current grid
  // in place, so verifying doesn't blank the grid you're working in.
  //
  // An empty similarity sort has two causes: nothing matches, or nothing
  // is embedded yet. Only the coverage count tells them apart, so the
  // loading view stays until it is in rather than naming the wrong one.
  const emptyCauseUnknown =
    !stats && lblSort !== "sequences" && sortResult?.detections.length === 0;
  const isLoading = (isSorting && !isBackgroundSort) || emptyCauseUnknown;

  const handleEmbedNow = async () => {
    try {
      const { job_id } = await projectsApi.reEmbed(projectId);
      setReEmbedJobId(job_id);
    } catch (err: unknown) {
      toast.error(err instanceof Error ? err.message : t("labels.toast.embedFailed", "Failed to start embedding"));
    }
  };

  // ── Unprocessed low-confidence tail ─────────────────────────────
  // MegaDetector runs untresholded; detections below the run's
  // classification gate were deliberately never embedded, so they
  // cannot appear in this grid. When the user's range slider digs
  // below the gate, count what exists there and offer the backfill.
  // Purely data-driven (embedding-existence, not settings), so it is
  // also correct for projects whose deployments ran under different
  // gates.
  const classificationGate =
    project?.classification_gate ?? DEFAULT_CLASSIFICATION_GATE;
  const unprocessedRangeMax = Math.min(
    classificationGate,
    lblFilters.max_confidence ?? 1,
  );
  const { data: unprocessed } = useQuery({
    queryKey: [
      "labels-unprocessed",
      projectId,
      effectiveFloor,
      unprocessedRangeMax,
    ],
    queryFn: () =>
      labelsApi.unprocessedCount(
        projectId,
        Math.max(effectiveFloor, MD_OUTPUT_CONFIDENCE_THRESHOLD),
        unprocessedRangeMax,
      ),
    enabled:
      !!project?.embedding_model_id &&
      effectiveFloor < classificationGate,
  });
  const unprocessedCount = unprocessed?.count ?? 0;

  // Similarity sort with no embeddings: rendered as a content-area
  // branch below (NOT a full early return), so the toolbar with the
  // sort dropdown stays visible and the user can switch to sequence sort.
  const similarityNeedsEmbeddings =
    !!stats && stats.embedded_detections === 0 && lblSort !== "sequences";

  const handleProcessUnprocessed = async () => {
    try {
      const { job_id } = await projectsApi.reEmbed(projectId, {
        min_confidence: Math.max(
          effectiveFloor,
          MD_OUTPUT_CONFIDENCE_THRESHOLD,
        ),
      });
      setReEmbedJobId(job_id);
    } catch (err: unknown) {
      toast.error(
        err instanceof Error ? err.message : t("labels.toast.processFailed", "Failed to start processing"),
      );
    }
  };

  // A focused view is a piece of work stepped into from the grid: an
  // animal's frames, a crop's look-alikes, or the suggestions review.
  // Each brings its own
  // selection, so it replaces the user's (label, verification and the
  // rest), the sort is fixed, and the counts, the verified bar and the
  // notices describe the grid behind. Showing controls that do nothing
  // is worse than none, so both keep only `FocusedViewBar`. What a
  // focused view never changes is the scope, the sites and dates
  // (`lib/label-scope.ts`): the review runs inside it and says so in
  // its bar, since the filter bar is hidden. A track is one clip at one
  // site, so the scope changes nothing there and its bar does not name
  // it. The frames view wins when both hold, because it can be opened
  // from a suggestion's card.
  const focused = ownList || reviewingSuggestions;
  const suggestionsLeft = allDetections.length;
  const focusedBar = openTrack
    ? {
        backLabel: reviewingSuggestions ? t("labels.focused.backSuggestions", "Back to suggestions") : t("labels.focused.backDetections", "Back to detections"),
        context: openTrackData?.file_name
          ? t("labels.focused.framesOf", "Frames the AI followed, {{file}}", { file: openTrackData.file_name })
          : t("labels.focused.frames", "Frames the AI followed"),
        onBack: closeTrackFrames,
      }
    : similarToId
      ? {
          backLabel: t("labels.focused.backDetections", "Back to detections"),
          // The picture is the reference: it stays when the example
          // gets its verdict and leaves the cards below.
          context: t("labels.focused.similar", "Similar to this crop, {{scope}}", { scope: scopeWords }),
          pictureUrl: similarData
            ? `${API_BASE_URL}${similarData.anchor.crop_url}`
            : undefined,
          onBack: closeSimilar,
        }
    : {
        backLabel: t("labels.focused.backDetections", "Back to detections"),
        // No number until the review has loaded, or it reads 0 first.
        context:
          isLoading || !hasResults
            ? t("labels.focused.suggestions", "Suggestions, {{scope}}", { scope: scopeWords })
            : t("labels.focused.suggestionsLeft", "Suggestions left: {{number}}, {{scope}}", {
                number: suggestionsLeft,
                scope: scopeWords,
              }),
        onBack: exitSuggestionsMode,
      };

  return (
    <div className="space-y-4">
      {!focused && (
      <VerifyFilterBar
        filters={toFilterBarFilters(lblFilters)}
        onChange={handleFilterBarChange}
        projectId={projectId}
        classificationModelId={classificationModelId}
        detectionFloor={project?.counting_threshold ?? 0}
        countBy="detection"
        // Liked / flagged as on Counts (a crop shows its file's marks);
        // the empty select stays Files-only, it means nothing per box.
        showLikedFlaggedEmpty
        showEmpty={false}
        confidenceFloorMode="open"
        verificationDefault="unverified"
      />
      )}

      <ReEmbedModal
        open={!!reEmbedJobId}
        onOpenChange={(open) => { if (!open) setReEmbedJobId(null); }}
        jobId={reEmbedJobId}
        onComplete={handleReEmbedComplete}
        onError={() => invalidateProjectData(queryClient, projectId)}
      />

      {!focused && (
      <VerifyToolbar>
        {/* Left: the controls that change what happens (analysis
            settings, sort, suggestions). Right: meta icons + progress,
            the glance-and-forget zone. */}
        {toolbarExtra}
        <SortSelector
          sort={lblSort}
          seed={null}
          availableSorts={LABELS_SORT_MODES}
          onChange={(next) => {
            if (isLabelSort(next)) setLblSort(next);
          }}
        />
        <SuggestionsToolbarPill
          projectId={projectId}
          scope={settledScope}
          onEnter={() => {
            preSuggestionsSortRef.current = lblSort;
            setLblSort("suggestions");
          }}
        />
        <div className="ml-auto flex items-center gap-1">
          <VerifyToolbarIcon
            icon={wide ? Minimize2 : Maximize2}
            title={wide ? t("labels.toolbar.exitFullWidth", "Exit full width") : t("labels.toolbar.fullWidth", "Full width")}
            onClick={toggleWide}
            active={wide}
          />
          <VerifyGuideLink step="labels" />
          <LabelsKeyboardPopover
            shortcuts={CROPS_SHORTCUTS}
            labelSlots={{
              shortcutLabels,
              onShortcutLabelsChange: updateShortcutLabels,
              labelOptions,
              labelOptionsLoading,
              projectId,
            }}
          />
          <LabelsSettings
            tileSize={tileSize}
            onTileSizeChange={setTileSize}
          />
          {sortResult && (
            <div className="ml-2">
              <VerifyProgressPill
                pct={pageProgress.pct}
                label="verified"
                title={pageProgress.title}
              />
            </div>
          )}
        </div>
      </VerifyToolbar>
      )}

      {/* Above every content branch, so loading, empty and capped
          states all keep their way out. */}
      {focused && <FocusedViewBar {...focusedBar} />}

      {similarToId && similarData && (
        <>
          {/* Nothing to cut when nothing is left. */}
          {allDetections.length > 0 && (
            <FindSimilarControls
              count={similarCount}
              shown={allDetections.length}
              onCountChange={changeSimilarCount}
            />
          )}
          {/* The filter bar is hidden here, so the way to reach the
              older crops is to go back, as in the suggestions review. */}
          {similarData.total_matching > similarData.total_loaded && (
            <Callout variant="info" size="compact">
              {t(
                "labels.cap.similar",
                "Searched the newest {{loaded}} of {{total}} embedded detections, capped to stay responsive. Go back and pick sites or a date range to search the rest.",
                {
                  loaded: formatNumber(similarData.total_loaded),
                  total: formatNumber(similarData.total_matching),
                },
              )}
            </Callout>
          )}
        </>
      )}

      {/* Warning when embeddings are PARTIAL: the grid shows the
          embedded ones and this offers to fill the rest. Requires
          embedded > 0 so it never overlaps the zero-embedding empty
          card below, and so "Embed now" is only offered when a working
          embedding model exists. Suppressed in sequence mode (shows all). */}
      {!focused &&
        lblSort !== "sequences" &&
        stats &&
        stats.embedded_detections > 0 &&
        stats.missing_embeddings > 0 && (
        <Callout
          variant="warning"
          title={t("labels.embed.missing", {
            count: stats.missing_embeddings,
            defaultValue_one: "{{count}} detection is not shown",
            defaultValue_other: "{{count}} detections are not shown",
          })}
          action={
            <Button variant="outline" size="sm" className="shrink-0" onClick={handleEmbedNow}>
              {t("labels.embed.now", "Embed now")}
            </Button>
          }
        >
          {t("labels.embed.missingHelp", "Sort by similarity only shows detections that have an embedding. A box you draw yourself does not come with one, and neither does anything analysed while embedding was switched off in settings. Switch to Sort by sequence to see all of them, or click \"Embed now\" to embed them.")}
        </Callout>
      )}

      {/* Unprocessed low-confidence tail in the selected range. Same as
          above: only meaningful for Sort by similarity. */}
      {!focused && lblSort !== "sequences" && unprocessedCount > 0 && (
        <Callout
          variant="info"
          title={t("labels.process.title", {
            count: unprocessedCount,
            number: formatNumber(unprocessedCount),
            defaultValue_one: "{{number}} more detection available in this confidence range",
            defaultValue_other: "{{number}} more detections available in this confidence range",
          })}
          action={
            <Button
              variant="outline"
              size="sm"
              className="shrink-0"
              onClick={handleProcessUnprocessed}
            >
              {t("labels.process.now", "Process now")}
            </Button>
          }
        >
          {t("labels.process.help", "These detections sit below the confidence at which this analysis identified species, so they were never processed for review. Process them to show them here as unlabeled animals. Your data exports include them either way.")}
        </Callout>
      )}

      {sortError ? (
        // Persistent error card. The common case is the max-detections
        // cap: the subprocess refuses to load a result set larger than
        // the user's limit. Without this the body would fall through to
        // the loading branch and spin forever after the error.
        <Card>
          <CardContent className="flex flex-col items-center justify-center py-16 text-center">
            <AlertTriangle className="h-10 w-10 text-warning-ink mb-4" />
            <p className="text-lg font-medium text-muted-foreground">
              {t("labels.error.title", "Could not load this view")}
            </p>
            <p className="text-sm text-muted-foreground mt-1 max-w-md">
              {sortError}
            </p>
            <Button
              variant="outline"
              size="sm"
              className="mt-4"
              onClick={() => sortMutation.mutate({ sort: lblSort })}
            >
              {t("common.tryAgain", "Try again")}
            </Button>
          </CardContent>
        </Card>
      ) : similarityNeedsEmbeddings ? (
        // No embeddings: similarity has nothing to walk. Sequence sort
        // works without them, so the sort dropdown stays visible above.
        // Simple rule: a model is set -> offer to embed; no model ->
        // nudge to where you pick one (settings for a project, the setup
        // step for a folder run), with no action.
        <Card>
          <CardContent className="flex flex-col items-center justify-center py-16 text-center">
            <Layers className="h-12 w-12 text-muted-foreground/50 mb-4" />
            <p className="text-lg font-medium text-muted-foreground">
              {t("labels.embed.needed", "Sort by similarity needs embeddings")}
            </p>
            <p className="text-sm text-muted-foreground mt-1 max-w-md">
              {project?.embedding_model_id
                ? t("labels.embed.neededEmbed", "Switch to Sort by sequence to review these detections, or embed them to enable similarity sorting.")
                : project?.mode === "folder_run"
                  ? t("labels.embed.neededRun", "Switch to Sort by sequence to review these detections, or run an analysis with an embedding model to enable similarity sorting.")
                  : t("labels.embed.neededModel", "Switch to Sort by sequence to review these detections, or pick an embedding model in the project settings to enable similarity sorting.")}
            </p>
            {project?.embedding_model_id && (
              <Button
                variant="outline"
                size="sm"
                className="mt-4"
                onClick={handleEmbedNow}
              >
                {t("labels.embed.now", "Embed now")}
              </Button>
            )}
          </CardContent>
        </Card>
      ) : isLoading || !hasResults ? (
        // Sort auto-runs, so !hasResults means the mutation has not
        // fired yet (e.g. stats still loading). Either way, show the
        // loading state.
        <div className="flex items-center justify-center h-64">
          <LabelsLoadingState
            progress={progress}
            sort={sortMutation.variables?.sort ?? lblSort}
          />
        </div>
      ) : similarToId && similarError ? (
        <Callout variant="warning" title={t("labels.similar.failed", "Could not find similar crops")}>
          {similarError.message}
        </Callout>
      ) : similarToId &&
        (similarPending || (similarFetching && allDetections.length === 0)) ? (
        // Also while a new search runs over an emptied list: the next
        // look-alikes are on their way, so this is not "none left" yet.
        <div className="flex items-center justify-center h-64">
          <LabelsLoadingState
            progress={null}
            sort={lblSort}
            message={t("labels.similar.loading", "Finding similar crops...")}
          />
        </div>
      ) : similarToId && allDetections.length === 0 ? (
        <Card>
          <CardContent className="flex flex-col items-center justify-center py-16 text-center">
            <Check className="h-8 w-8 mb-3 text-primary" />
            <p className="text-lg font-medium">{t("labels.similar.emptyTitle", "No similar crops left")}</p>
            <p className="text-sm text-muted-foreground mt-1 max-w-md">
              {t("labels.similar.empty", "There are no unverified detections left to show here. Go back to your detections to keep verifying.")}
            </p>
          </CardContent>
        </Card>
      ) : openTrack && openTrackPending ? (
        // An open track's frames are one request; until it answers the
        // list is empty, and the empty state below would call that "all
        // verified". Say what is happening instead.
        <div className="flex items-center justify-center h-64">
          <LabelsLoadingState
            progress={null}
            sort={lblSort}
            message={t("labels.track.loading", "Loading the frames...")}
            hint={
              // The backend decodes the first chunk of the track's frames
              // before it answers, so this wait is where a slow drive
              // shows. Past a few seconds, say so.
              <SlowHint key={openTrack.trackId} />
            }
          />
        </div>
      ) : openTrack && openTrackFailed ? (
        <Callout variant="warning">{t("labels.track.failed", "Could not load the frames of this track.")}</Callout>
      ) : reviewingSuggestions && !openTrack && allDetections.length === 0 ? (
        <Card>
          <CardContent className="flex flex-col items-center justify-center py-16 text-center">
            <Check className="h-8 w-8 mb-3 text-primary" />
            <p className="text-lg font-medium">{t("labels.suggestions.emptyTitle", "No suggestions left")}</p>
            <p className="text-sm text-muted-foreground mt-1 max-w-md">
              {t("labels.suggestions.empty", "There are no more label suggestions to check here right now. Go back to your labels to keep verifying.")}
            </p>
          </CardContent>
        </Card>
      ) : allDetections.length === 0 && totalCount > 0 && isCapped ? (
        // Its own case: the grid is empty because the result was
        // truncated, not because the work is done, and the fix is a
        // reload rather than a filter change.
        <div className="flex flex-col items-center justify-center py-20 text-center text-muted-foreground">
          <Check className="h-8 w-8 mb-3 text-muted-foreground/60" />
          <p className="text-sm">
            {t("labels.cap.allVerified", "You've verified all {{number}} loaded labels.", {
              count: loadedCount,
              number: formatNumber(loadedCount),
            })}
          </p>
          <p className="text-xs mt-1">
            {t("labels.cap.notLoaded", "{{number}} more aren't loaded yet.", {
              count: totalMatching - loadedCount,
              number: formatNumber(totalMatching - loadedCount),
            })}
          </p>
          <Button variant="outline" size="sm" className="mt-4" onClick={reload}>
            {t("labels.cap.reload", "Reload")}
          </Button>
        </div>
      ) : allDetections.length === 0 ? (
        <GridEmptyState
          thisTabLeft={thisTabLeft}
          otherTabLeft={otherTabLeft}
          totalLabels={totalLabels}
          viewFinished={totalCount > 0}
          viewCount={totalCount}
          tabHasNothing={totalLabels > 0 && thisTabLeft === 0 && totalCount === 0}
          kind="crops"
          onClearFilters={() => setLblFilters({})}
          onSwitchTab={onSwitchTab}
        />
      ) : (
        <div style={{ paddingBottom: selectedIds.size > 0 ? 80 : 0 }}>
          {/* The cap is the sorted list's; a list of the grid's own (a
              track, look-alikes) is not that list.
              In the review, verifying does not shrink the pool (verified
              crops stay in it, they vote). Narrowing the scope does, and
              the filter bar is hidden here, so it says to go back. */}
          {isCapped && !ownList && (resultSort === "suggestions" ? (
            <Callout variant="info" size="compact" className="mb-3">
              {t(
                "labels.cap.suggestions",
                "Suggestions were found in the newest {{loaded}} of {{total}} embedded detections, capped to stay responsive. Go back and pick sites or a date range to check the rest.",
                capNumbers,
              )}
            </Callout>
          ) : (
            <Callout
              variant="info"
              size="compact"
              className="mb-3"
              action={
                <Button
                  variant="outline"
                  size="sm"
                  className="min-h-7 py-0.5"
                  onClick={reload}
                >
                  {t("labels.cap.reload", "Reload")}
                </Button>
              }
            >
              {resultSort === "similarity"
                ? t(
                    "labels.cap.similarity",
                    "Showing the newest {{loaded}} of {{total}} embedded detections, capped to stay responsive. Verify some and reload to bring in more, or narrow the filters.",
                    capNumbers,
                  )
                : t(
                    "labels.cap.sequences",
                    "Showing the newest {{loaded}} of {{total}} detections, capped to stay responsive. Verify some and reload to bring in more, or narrow the filters.",
                    capNumbers,
                  )}
            </Callout>
          ))}
          <CropGrid
            ref={cropGridRef}
            detections={allDetections}
            selectedIds={selectedIds}
            onSelect={handleSelect}
            onDoubleClick={handleCardClick}
            // Absent while a track is open: its frames are not tracks
            // themselves, so they carry no badge. Absent among
            // look-alikes too, so the two views never nest.
            onOpenTrack={ownList ? undefined : openTrackFrames}
            // From the main grid only: no focused view opens another.
            onFindSimilar={focused ? undefined : openSimilar}
            onBackgroundClick={clearSelection}
            onRelabelCohort={relabelCohort}
            onDismissCohort={dismissCohort}
            onSelectSequence={(ids) => setSelectedIds(new Set(ids))}
            tileSize={tileSize}
            dividers={
              // Tie dividers to the sort that PRODUCED the current
              // result, not the user's dropdown selection. Otherwise the
              // brief window after switching modes, where the old result
              // lingers until the new sort lands, paints the wrong
              // dividers over the old data.
              //
              // An open track has none at all: its cards are one
              // animal's frames, all from one file and one sequence, so
              // every divider rule would draw a single header over the
              // lot and the cohort scan would tear them into groups that
              // mean nothing. Look-alikes have none either: their order
              // is the ranking.
              ownList
                ? "none"
                : resultSort === "suggestions"
                  ? "cohort"
                  : resultSort === "sequences"
                    ? "sequence"
                    : "none"
            }
          />
        </div>
      )}

      <BulkActionBar
        selectedIds={selectedIds}
        onDeselectAll={clearSelection}
        labelOptions={labelOptions}
        labelOptionsLoading={labelOptionsLoading}
        onActionComplete={() => handleActionComplete("change")}
        onRelabel={handleBulkRelabel}
        expandTracks={openTrack === null}
        onVerify={handleBulkVerify}
        onUnverify={handleBulkUnverify}
        showUnverify={selectionHasVerified}
        onMarkFalse={handleBulkMarkFalse}
        onMarkUnknown={handleBulkMarkUnknown}
        onMatchMajority={handleMatchMajority}
        majorityLabel={majorityLabel}
        projectId={projectId}
        relabelOpen={relabelOpen}
        onRelabelOpenChange={setRelabelOpen}
        onUndo={undo.undo}
        canUndo={undo.canUndo}
      />

      <LabelsWelcomePopover open={showWelcome} onDismiss={handleDismissWelcome} />
      <DetectionDetailModal
        detection={detailDetection}
        open={!!detailDetection}
        onOpenChange={(open) => {
          if (!open) setDetailDetection(null);
        }}
        onActionComplete={handleActionComplete}
        expandTracks={openTrack === null}
        projectId={projectId}
        scope={scope}
        onFindSimilar={focused ? undefined : openSimilar}
        labelOptions={labelOptions}
        labelOptionsLoading={labelOptionsLoading}
        // The view owns its API calls and pushes their `before` on the
        // shared undo stack itself; these callbacks only patch the grid.
        undo={undo}
        onRelabel={(detectionId, label, category) => {
          applyDetectionAction([detectionId], (d) => ({
            ...d,
            label: label ?? category ?? null,
            ...(category ? { category } : {}),
            // Clear BOTH names so the display falls back to the new
            // label; leaving the old common_name would keep showing the
            // previous label until a refetch fills the canonical names.
            common_name: null,
            scientific_name: null,
            label_taxonomy_id: null,
            neighbor_top_label: null,
            neighbor_top_scientific_name: null,
            verified: true,
          }), "change");
        }}
        onMarkFalse={(detectionId) => {
          applyDetectionAction([detectionId], (d) => ({
            ...d,
            /* eslint-disable i18next/no-literal-string -- a stored label */
            label: "false detection",
            common_name: "False detection",
            scientific_name: "False detection",
            /* eslint-enable i18next/no-literal-string */
            label_taxonomy_id: null,
            neighbor_top_label: null,
            neighbor_top_scientific_name: null,
            verified: true,
          }), "change");
        }}
        onMarkUnknown={(detectionId) => {
          applyDetectionAction([detectionId], (d) => ({
            ...d,
            /* eslint-disable i18next/no-literal-string -- a stored label */
            label: "unknown",
            common_name: "Unknown",
            scientific_name: "Unknown",
            /* eslint-enable i18next/no-literal-string */
            label_taxonomy_id: null,
            neighbor_top_label: null,
            neighbor_top_scientific_name: null,
            verified: true,
          }), "change");
        }}
        onVerify={(detectionId, verified = true) => {
          applyDetectionAction([detectionId], (d) => ({ ...d, verified }), "verify");
        }}
        // The rail's flag/like: patch every crop of that file so the
        // corner badges follow without a re-sort. Not undoable — F is
        // its own undo.
        onFileTriaged={(fileId, patch) => {
          patchLocalDetections((d) =>
            d.file_id === fileId ? { ...d, ...patch } : d,
          );
        }}
        position={
          detailDetection
            ? `${detailNavList.findIndex((d) => d.detection_id === detailDetection.detection_id) + 1} / ${detailNavList.length}`
            : undefined
        }
        onNavigate={(direction) => {
          if (!detailDetection) return false;
          // The modal patches a crop and asks for the next one in the
          // same tick, before React re-renders, so the memoised list
          // still holds the crop as it was. The pinned copies are
          // patched synchronously; read the flags from them, or the
          // last unverified crop is found "unverified" again and shown
          // a second time instead of closing the view.
          const pinned = detailNavRef.current;
          const list = detailNavList.map(
            (d) => pinned?.byId.get(d.detection_id) ?? d,
          );
          const idx = list.findIndex(
            (d) => d.detection_id === detailDetection.detection_id
          );
          if (idx === -1) return false;

          if (direction === "nextUnverified") {
            // Find next unverified after current index, wrapping around
            for (let i = 1; i <= list.length; i++) {
              const candidate = list[(idx + i) % list.length];
              if (!candidate.verified) {
                setDetailDetection(candidate);
                return true;
              }
            }
            // All verified — close the sheet
            toast.success(t("labels.toast.allVerified", "All labels verified"));
            setDetailDetection(null);
            return false;
          }

          const nextIdx =
            direction === "next"
              ? Math.min(idx + 1, list.length - 1)
              : Math.max(idx - 1, 0);
          if (nextIdx === idx) return false;
          setDetailDetection(list[nextIdx]);
          return true;
        }}
      />
    </div>
  );
}


