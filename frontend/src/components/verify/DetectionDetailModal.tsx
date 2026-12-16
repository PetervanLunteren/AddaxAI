/**
 * DetectionDetailModal - centered two-panel dialog showing full detection details.
 *
 * Left panel: source image with bbox overlay (dark background).
 * Right panel: crop, metadata, label agreement, and action buttons.
 * Supports prev/next navigation and verify-and-advance (Enter) for rapid review.
 */

import { t } from "i18next";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Trans } from "react-i18next";
import { useMutation, useQuery } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import {
  Ban,
  Check,
  CircleHelp,
  CircleMinus,
  ImageOff,
  Play,
  ScanSearch,
  SquareDashed,
  Tag,
} from "lucide-react";
import { toast } from "sonner";
import { Button } from "../ui/button";
import { Kbd } from "../ui/kbd";
import { fileQueryOptions } from "../../api/files";
import { detectionsApi } from "../../api/detections";
import { labelsApi } from "../../api/labels";
import { sequencesApi } from "../../api/sequences";
import { projectQueryOptions } from "../../api/projects";
import { API_BASE_URL } from "../../lib/api-client";
import { formatCameraTime } from "../../lib/datetime";
import { formatLocale } from "../../lib/locale";
import { formatDecimals } from "../../lib/numbers";
import { frameImageUrl } from "../../lib/clip-frames";
import type { LabelScope } from "../../lib/label-scope";
import { frameBoxes, samplingStep, trackGaps, trackPath } from "../../lib/track-utils";
import { TrackSpan } from "./TrackTimeline";
import {
  getDetectionColor,
  getDetectionDisplayName,
  stillFrameFor,
} from "../../lib/detection-utils";
import { reportMissingMedia } from "../../hooks/useBrokenDeployments";
import { FrameWait } from "./FrameWait";
import { FrameThumbnail } from "./FrameThumbnail";
import { ContextCard } from "./ContextCard";
import {
  computePillLayout,
  placePill,
  svgRoundedRectPath,
  lineY,
  FONT, OVERLAY_FONT_FAMILY, TEXT_START_X,
  BBOX_STROKE_WIDTH, BBOX_OPACITY, BBOX_CORNER_RADIUS,
  DIM_FILL, PILL_BG,
} from "../../lib/detection-overlay";
import type { DetectionSummary } from "../../api/types";
import type { LabelOption } from "../../hooks/useLabelOptions";
import { AnnotationCanvas } from "./AnnotationCanvas";
import { LabelPicker } from "./LabelPicker";
import { QuickLabelButtons } from "./QuickLabelButtons";
import { shortcutSlotFromKey, useShortcutLabels } from "../../hooks/useShortcutLabels";
import type { UndoStack } from "./useUndoStack";
import { ViewerToolRail } from "./ViewerToolRail";
import { useFileTriage, useImageAdjust } from "./viewer-tools";
import { downloadBlob } from "../../lib/download";
import { basename } from "../../lib/path-utils";
import { resolveSpeciesName } from "../../lib/species-name-mode";
import { DetailCard, VerifyDetailShell } from "./VerifyDetailShell";
import { PictureCard } from "./PictureCard";
import { TruncateStart } from "@/components/ui/truncate-start";
import { useSpeciesColorsVersion } from "../../utils/species-colors";
import type { DetectionActionKind } from "../../lib/invalidate-label-queries";

interface DetectionDetailModalProps {
  detection: DetectionSummary | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Runs after each action's API call answers, with what it changed. */
  onActionComplete: (kind: DetectionActionKind) => void;
  /** The grid's undo history. This view runs its own API calls and
   *  pushes their `before` here; drawing a box clears it. Cmd+Z is the
   *  grid's handler, which stays live while this view is open. */
  undo: UndoStack;
  onRelabel?: (detectionId: string, label: string | null, category?: string) => void;
  /** False while a track is opened: a verdict from here stays on this
   *  frame instead of reaching the whole animal and its card, the same
   *  rule as the action bar and the keyboard shortcuts. */
  expandTracks?: boolean;
  /** Optimistic mark-false callback so parent can patch local state before navigating. */
  onMarkFalse?: (detectionId: string) => void;
  /** Optimistic mark-unknown callback (real observation, keeps category). */
  onMarkUnknown?: (detectionId: string) => void;
  /** Optimistic verify callback so parent can patch local state before navigating. */
  onVerify?: (detectionId: string, verified?: boolean) => void;
  /** Optimistic flag/like callback: the rail (or F) toggled a mark on
   *  the detection's file, so the grid can patch that file's crops. */
  onFileTriaged?: (
    fileId: string,
    patch: { file_flagged?: boolean; file_favorited?: boolean },
  ) => void;
  /** Navigate to adjacent detection. Return false if at boundary. */
  onNavigate?: (direction: "prev" | "next" | "nextUnverified") => boolean;
  /** Current position, e.g. "3 / 48" */
  position?: string;
  /** The project: its neighbours, settings and quick labels. */
  projectId: string;
  /** Sites and dates the look-alikes are taken from: the scope the
   *  page works in (`lib/label-scope.ts`), so they are the same crops
   *  that vote on a suggestion. */
  scope?: LabelScope;
  /** Step into the look-alikes of this crop (find similar). The host
   *  closes this window and swaps its grid. Left out where a focused
   *  view is already open, and the button is then not shown. */
  onFindSimilar?: (detection: DetectionSummary) => void;
  /** Available label options for the relabel picker. */
  labelOptions?: LabelOption[];
  labelOptionsLoading?: boolean;
}

/** The label pill on a box: category and confidence, species below when
 *  there is one. One pill for the focused box and for every other box,
 *  so what a box is reads the same everywhere; the dim overlay is what
 *  sets the focused one apart, not a second style. */
function BoxPill({
  pill,
  x,
  y,
  s,
}: {
  pill: ReturnType<typeof computePillLayout>;
  x: number;
  y: number;
  s: number;
}) {
  return (
    <g transform={`translate(${x}, ${y}) scale(${s})`}>
      <rect
        x={0} y={0}
        width={pill.pillWidth} height={pill.pillHeight}
        rx={BBOX_CORNER_RADIUS}
        fill={PILL_BG}
      />
      {pill.lines.map((text, line) => (
        <text
          key={line}
          x={TEXT_START_X} y={lineY(line)}
          fill="white"
          fontSize={FONT}
          fontFamily={OVERLAY_FONT_FAMILY}
          dominantBaseline="hanging"
        >
          {text}
        </text>
      ))}
    </g>
  );
}

export function DetectionDetailModal({
  detection,
  open,
  onOpenChange,
  onActionComplete,
  undo,
  onRelabel,
  expandTracks = true,
  onMarkFalse,
  onMarkUnknown,
  onVerify,
  onFileTriaged,
  onNavigate,
  position,
  projectId,
  scope,
  onFindSimilar,
  labelOptions = [],
  labelOptionsLoading = false,
}: DetectionDetailModalProps) {
  // Repaint when the project's colour map lands or changes.
  useSpeciesColorsVersion();
  const [viewport, setViewport] = useState({
    width: window.innerWidth,
    height: window.innerHeight,
  });
  const [forceOpenPicker, setForceOpenPicker] = useState(false);

  // Draw a box (D): an animal the detector missed gets its box right
  // here, on this photo. While on, the image panel hands itself to
  // `AnnotationCanvas`, the Files viewer's drawing surface, so there is
  // one drawing code in the app. The canvas saves the box on release
  // and switches draw mode off; `drawnId` then points the picker at
  // the new box for its species, after which this crop is unchanged
  // and still open. One box per press, like the Files viewer.
  const [drawMode, setDrawMode] = useState(false);
  const [drawnId, setDrawnId] = useState<string | null>(null);
  // `drawnId` is still set when "Add new label" hands its label over:
  // the picker reports its close only after `onSelect` (`LabelPicker`,
  // `handleTaxonomySheetClose`), so the label lands on the drawn box.
  const openCropPicker = useCallback(() => setForceOpenPicker(true), []);
  // The project's quick labels: the number keys and the side panel's
  // "Set to" buttons.
  const { shortcutLabels } = useShortcutLabels(projectId);

  // Source-image zoom (scroll wheel) + pan (drag while zoomed). The
  // image-detail modals zoom via a Konva stage, but this modal shows a
  // plain <img> + SVG overlay, so we scale their shared wrapper with a
  // CSS transform instead. Same scroll-to-zoom interaction, lighter
  // mechanism. The SVG sits exactly over the image, so scaling the
  // wrapper keeps the bbox aligned for free.
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  // The shared rail's state (same as the Counts modal and the Files
  // viewer): brightness/contrast on the source image, the box toggle,
  // and the flag/like writes the F key shares.
  const [boxesHidden, setBoxesHidden] = useState(false);
  const { imageFilter } = useImageAdjust();
  // The base hook's writes, plus the grid's optimistic patch: the crops
  // of a flagged file show the badge without waiting for a re-sort.
  const baseTriage = useFileTriage();
  const triage = useMemo(
    () => ({
      ...baseTriage,
      // Mirror the hook's while-pending guard: a swallowed press must
      // not patch the grid either, or the badge would flip with no
      // write behind it.
      toggleFlag: (f: Parameters<typeof baseTriage.toggleFlag>[0]) => {
        if (baseTriage.pending) return;
        baseTriage.toggleFlag(f);
        onFileTriaged?.(f.id, { file_flagged: !f.flagged });
      },
      toggleLike: (f: Parameters<typeof baseTriage.toggleLike>[0]) => {
        if (baseTriage.pending) return;
        baseTriage.toggleLike(f);
        onFileTriaged?.(f.id, { file_favorited: !f.favorited });
      },
    }),
    [baseTriage, onFileTriaged],
  );
  const [isPanning, setIsPanning] = useState(false);
  const [imageFailed, setImageFailed] = useState(false);
  // Which still has loaded. A frame off the cover is decoded from the
  // clip on request; while it is on its way the slow-drive line may
  // show, as over the viewer's still, and a new frame starts a new wait.
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null);
  const imagePanelRef = useRef<HTMLDivElement | null>(null);
  const panStartRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);
  const wheelTeardownRef = useRef<(() => void) | null>(null);

  // Callback ref: attach the wheel listener the instant the panel DOM
  // node mounts (and detach on unmount). A native listener is required
  // because React makes its synthetic onWheel passive, so e.preventDefault
  // there is a no-op and the page would scroll instead of zooming. Doing
  // this via useEffect+ref proved racy with the dialog portal, so the
  // callback ref guarantees the node exists when we bind.
  const attachImagePanel = useCallback((node: HTMLDivElement | null) => {
    wheelTeardownRef.current?.();
    wheelTeardownRef.current = null;
    imagePanelRef.current = node;
    if (!node) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = node.getBoundingClientRect();
      const cx = e.clientX - rect.left - rect.width / 2;
      const cy = e.clientY - rect.top - rect.height / 2;
      setZoom((z0) => {
        const factor = e.deltaY > 0 ? 0.9 : 1.1;
        const z1 = Math.min(5, Math.max(1, z0 * factor));
        if (z1 === z0) return z0;
        setPan((p0) => {
          if (z1 === 1) return { x: 0, y: 0 };
          const ratio = z1 / z0;
          return { x: cx - (cx - p0.x) * ratio, y: cy - (cy - p0.y) * ratio };
        });
        return z1;
      });
    };
    node.addEventListener("wheel", onWheel, { passive: false });
    wheelTeardownRef.current = () => node.removeEventListener("wheel", onWheel);
  }, []);

  // Track viewport size for responsive modal sizing
  useEffect(() => {
    const handleResize = () => {
      setViewport({ width: window.innerWidth, height: window.innerHeight });
    };
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  // Reset zoom/pan when the detection changes or the modal closes.
  // `imageFailed` rides along: stepping from a missing file to a present
  // one must not keep showing the placeholder. Draw mode too: a
  // crosshair must not follow you onto the next crop.
  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setImageFailed(false);
    setDrawMode(false);
    setDrawnId(null);
  }, [detection?.detection_id, open]);

  // Drag to pan while zoomed in. Global listeners so the drag survives
  // the cursor leaving the panel. Pan is clamped to the scaled overflow
  // so the image can't be dragged out of its frame.
  useEffect(() => {
    if (!isPanning) return;
    const onMove = (e: PointerEvent) => {
      const start = panStartRef.current;
      if (!start) return;
      let nx = start.panX + (e.clientX - start.x);
      let ny = start.panY + (e.clientY - start.y);
      const rect = imagePanelRef.current?.getBoundingClientRect();
      if (rect) {
        const maxX = (rect.width / 2) * (zoom - 1);
        const maxY = (rect.height / 2) * (zoom - 1);
        nx = Math.max(-maxX, Math.min(maxX, nx));
        ny = Math.max(-maxY, Math.min(maxY, ny));
      }
      setPan({ x: nx, y: ny });
    };
    const onUp = () => {
      setIsPanning(false);
      panStartRef.current = null;
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [isPanning, zoom]);

  // Load full file data to get image dimensions and detection bbox.
  const { data: fileData } = useQuery({
    ...fileQueryOptions(detection?.file_id ?? ""),
    enabled: open && !!detection?.file_id,
  });

  // Load the detection's sequence for the chronological-context card. Reuses
  // the same endpoint the Counts modal uses, so it shows every frame of
  // the sequence regardless of embeddings. Absent when sequence clustering
  // hasn't run (sequence_id is null).
  const { data: sequenceData } = useQuery({
    queryKey: ["sequence", detection?.sequence_id],
    queryFn: () => sequencesApi.get(detection!.sequence_id!),
    enabled: open && !!detection?.sequence_id,
  });
  const sequenceFiles = sequenceData?.files ?? [];

  // Project detection threshold for the context thumbnails' box overlay.
  // Shared query key with the rest of the app, so usually a cache hit.
  const { data: project } = useQuery({
    ...projectQueryOptions(projectId),
    enabled: open,
  });
  const detectionThreshold = project?.counting_threshold ?? 0;

  // "Open in Files": close this modal and hand the file to the Files
  // tab's viewer (`lbl_file` is consumed by FilesTab), where the whole
  // photo is the unit and Verify means the file. The escape hatch for
  // "I want to judge the picture, not this box".
  const [, setSearchParams] = useSearchParams();
  const openInFiles = useCallback(() => {
    if (!detection) return;
    onOpenChange(false);
    // A track card hands its track along, so the viewer opens the clip on
    // that animal rather than on the best frame.
    const trackId = fileData?.detections.find((d) => d.id === detection.detection_id)?.track_id;
    setSearchParams((prev) => {
      const sp = new URLSearchParams(prev);
      sp.set("view", "files");
      sp.set("lbl_file", detection.file_id);
      if (trackId) sp.set("lbl_track", trackId);
      else sp.delete("lbl_track");
      return sp;
    });
  }, [detection, fileData, onOpenChange, setSearchParams]);

  /** The species for a box just drawn. The grid's `bulk-relabel`, which
   *  also verifies that box; this crop is not touched. The refresh
   *  redraws the photo with the new box and its pill. */
  const nameDrawnBox = useCallback(
    (id: string, option: LabelOption) => {
      setDrawnId(null);
      detectionsApi
        .bulkRelabel([id], option.label, option.category)
        .then((r) => {
          undo.push(r.before);
          onActionComplete("change");
        })
        .catch((err: Error) => toast.error(err.message));
    },
    [onActionComplete, undo],
  );

  /** The rail's Download: the crop this modal is about, saved as a
   *  file. The whole annotated photo is the Files viewer's download, so
   *  this stays the cheap honest thing. */
  const downloadCrop = useCallback(async () => {
    if (!detection) return;
    try {
      const resp = await fetch(`${API_BASE_URL}${detection.crop_url}`);
      if (!resp.ok) throw new Error(t("viewer.download.cropFailed", "Could not fetch the crop ({{status}})", { status: resp.status }));
      const stem = basename(fileData?.file_path ?? "detection").replace(
        /\.[^.]+$/,
        "",
      );
      // eslint-disable-next-line i18next/no-literal-string -- a file name
      downloadBlob(await resp.blob(), `${stem}_crop.jpg`);
    } catch (err) {
      toast.error((err as Error).message);
    }
  }, [detection, fileData?.file_path]);

  // What the "similar crops" card shows, null when there is no card: a
  // verified crop has none, and only the similarity and suggestions sorts
  // fill the agreement. The card and its search below both go by this.
  const neighborAgreement =
    detection && !detection.verified ? detection.neighbor_agreement : null;

  // Fetch 10 nearest neighbors for the card's thumbnails. Only when the
  // card is drawn: each search is a new Python process that reads the
  // project's embeddings, seconds on a large project, on every crop.
  const { data: neighborsData } = useQuery({
    queryKey: ["detection-neighbors", detection?.detection_id, scope],
    // Aborted by React Query when the modal closes or steps to another
    // crop before the answer arrives, so the backend stops the search.
    queryFn: ({ signal }) =>
      labelsApi.search(
        projectId,
        {
          anchor_detection_id: detection!.detection_id,
          filters: scope,
          limit: 10,
        },
        signal,
      ),
    enabled: open && neighborAgreement != null,
  });

  // The button's Verify / Unverify toggle. Through the bulk route, the
  // one path every verify in the app takes, which answers `before`.
  const verifyMutation = useMutation({
    // The bulk route, for one id: it is the one that takes `expandTracks`.
    mutationFn: () =>
      detectionsApi.bulkVerify([detection!.detection_id], !detection!.verified, expandTracks),
    onSuccess: (r) => {
      undo.push(r.before);
      onVerify?.(detection!.detection_id, !detection!.verified);
      onActionComplete("verify");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const relabelMutation = useMutation({
    mutationFn: ({ label, category }: { label: string | null; category?: string }) =>
      detectionsApi.bulkRelabel([detection!.detection_id], label, category, expandTracks),
    onSuccess: (r, { label, category }) => {
      undo.push(r.before);
      onRelabel?.(detection!.detection_id, label, category);
      onActionComplete("change");
      onNavigate?.("nextUnverified");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const markFalseMutation = useMutation({
    mutationFn: () =>
      // eslint-disable-next-line i18next/no-literal-string -- a stored label
      detectionsApi.bulkRelabel([detection!.detection_id], "false detection", undefined, expandTracks),
    onSuccess: (r) => {
      undo.push(r.before);
      onMarkFalse?.(detection!.detection_id);
      onActionComplete("change");
      onNavigate?.("nextUnverified");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const markUnknownMutation = useMutation({
    mutationFn: () =>
      detectionsApi.bulkRelabel([detection!.detection_id], "unknown", undefined, expandTracks),
    onSuccess: (r) => {
      undo.push(r.before);
      onMarkUnknown?.(detection!.detection_id);
      onActionComplete("change");
      onNavigate?.("nextUnverified");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  // Verify current detection and advance to next unverified
  const handleVerifyAndAdvance = useCallback(() => {
    if (!detection || detection.verified) {
      // Already verified — just advance
      onNavigate?.("nextUnverified");
      return;
    }
    // Patch local state immediately so navigation sees updated verified status
    onVerify?.(detection.detection_id);
    onNavigate?.("nextUnverified");
    // Fire API call in background. The undo entry needs the `before`
    // it answers, so it is pushed on response; two Enters in quick
    // succession can therefore land in response order, which is fine.
    detectionsApi
      .bulkVerify([detection.detection_id], true, expandTracks)
      .then((r) => {
        undo.push(r.before);
        onActionComplete("verify");
      })
      .catch((err: Error) => toast.error(err.message));
  }, [detection, expandTracks, onActionComplete, onNavigate, onVerify, undo]);

  // Keyboard navigation while modal is open
  useEffect(() => {
    if (!open || !onNavigate) return;

    function handleKeyDown(e: KeyboardEvent) {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      // Keys inside a popover (the rail's brightness sliders) belong to
      // the popover: without this, arrow keys on the slider also paged
      // the viewer.
      if (
        e.target instanceof HTMLElement &&
        e.target.closest("[data-radix-popper-content-wrapper]")
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      const key = e.key.toLowerCase();

      // Mid-drawing, the verdict keys and the arrows would act on the
      // crop under the crosshair, or step away from the photo being
      // drawn on. Only D (off again) works; Escape closes the view, as
      // in the Files viewer.
      if (drawMode && key !== "d") return;

      if (e.key === "ArrowLeft") {
        e.preventDefault();
        onNavigate!("prev");
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        onNavigate!("next");
      } else if (e.key === "Enter") {
        e.preventDefault();
        handleVerifyAndAdvance();
      } else if (key === "x" || e.key === "Backspace" || e.key === "Delete") {
        // Backspace/Delete alias X, as everywhere on the Labels page.
        e.preventDefault();
        if (!markFalseMutation.isPending) markFalseMutation.mutate();
      } else if (key === "u") {
        e.preventDefault();
        if (!markUnknownMutation.isPending) markUnknownMutation.mutate();
      } else if (key === "r") {
        e.preventDefault();
        openCropPicker();
      } else if (key === "a") {
        e.preventDefault();
        if (
          detection?.neighbor_top_label &&
          detection.neighbor_top_label !== detection.label &&
          !relabelMutation.isPending
        ) {
          relabelMutation.mutate({
            label: detection.neighbor_top_label,
            category: detection.category,
          });
        }
      } else if (key === "b") {
        // The rail's box toggle, the same key as everywhere.
        e.preventDefault();
        setBoxesHidden((v) => !v);
      } else if (key === "f") {
        // Flag the detection's file for review.
        e.preventDefault();
        if (fileData) triage.toggleFlag(fileData);
      } else if (key === "d") {
        // Draw a box, the Files viewer's key. Needs the file row the
        // canvas is built from.
        e.preventDefault();
        if (fileData) setDrawMode((v) => !v);
      } else if (shortcutSlotFromKey(e) !== null) {
        // A quick label, as in the grids and the Files viewer. An
        // empty slot does nothing.
        const option = shortcutLabels[shortcutSlotFromKey(e)!];
        if (!option) return;
        e.preventDefault();
        if (!relabelMutation.isPending) {
          relabelMutation.mutate({ label: option.label, category: option.category });
        }
      }
    }

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [
    open,
    onNavigate,
    drawMode,
    openCropPicker,
    handleVerifyAndAdvance,
    markFalseMutation,
    markUnknownMutation,
    relabelMutation,
    shortcutLabels,
    detection,
    onOpenChange,
    fileData,
    triage,
  ]);

  // Calculate modal dimensions to tightly fit the image + sidebar panel.
  // Keep previous size while loading to avoid a resize flash between images.
  const PANEL_W = 320;
  const IMAGE_PAD = 16;
  // The shared tool rail's column (button width plus its padding), now
  // part of the tightly-fitted dialog width.
  const RAIL_W = 44;
  const lastModalStyle = useRef<{ width: number; height: number } | null>(null);
  const modalStyle = useMemo(() => {
    const maxW = viewport.width * 0.95;
    const maxH = viewport.height * 0.95;

    if (!fileData?.width_px || !fileData?.height_px) {
      return lastModalStyle.current ?? { width: maxW, height: maxH };
    }

    const maxImgW = maxW - PANEL_W - RAIL_W;
    const maxImgH = maxH - IMAGE_PAD;

    const scale = Math.min(
      maxImgW / fileData.width_px,
      maxImgH / fileData.height_px,
      1
    );
    const imgDisplayW = fileData.width_px * scale;
    const imgDisplayH = fileData.height_px * scale;

    const style = {
      width: Math.round(imgDisplayW + PANEL_W + RAIL_W),
      height: Math.round(imgDisplayH + IMAGE_PAD),
    };
    lastModalStyle.current = style;
    return style;
  }, [fileData?.width_px, fileData?.height_px, viewport]);

  if (!detection) return null;

  const suggestedName = resolveSpeciesName({
    common_name: detection.neighbor_top_common_name,
    scientific_name: detection.neighbor_top_scientific_name,
    label: detection.neighbor_top_label,
  });

  // Find the matching detection in file data for bbox
  const fullDetection = fileData?.detections.find(
    (d) => d.id === detection.detection_id
  );

  const imgW = fileData?.width_px || 1;
  const imgH = fileData?.height_px || 1;
  // A track's card shows the frame its representative box is on, which
  // has its own still; every other detection shows the file's default.
  const stillFrame =
    fileData && fullDetection ? stillFrameFor(fileData, fullDetection) : undefined;
  const stillSrc = frameImageUrl(detection.file_id, stillFrame);
  const stillLoading = loadedSrc !== stillSrc;
  const quotedName = (
    <TruncateStart title={getDetectionDisplayName(detection)}>
      &ldquo;{getDetectionDisplayName(detection)}&rdquo;
    </TruncateStart>
  );

  return (
    <VerifyDetailShell
      open={open}
      onOpenChange={onOpenChange}
      title={t("viewer.detection.title", "{{name}} detection detail", {
        name: getDetectionDisplayName(detection),
      })}
      width={modalStyle.width}
      height={modalStyle.height}
      position={position}
      onNavigate={onNavigate}
      // The shared rail: how you look at the picture, identical to the
      // Counts modal and the Files viewer. Download here means the crop;
      // the whole annotated photo is the Files viewer's download.
      toolbar={
        <ViewerToolRail
          boxesHidden={boxesHidden}
          onToggleBoxes={() => setBoxesHidden((v) => !v)}
          file={fileData}
          triage={triage}
          downloadLabel={t("viewer.download.crop", "Download crop")}
          onDownload={downloadCrop}
        />
      }
      // Scroll to zoom, drag to pan when zoomed, double-click to reset.
      // The shell owns the panel's classes; the behaviour stays here.
      // Not while drawing: the canvas has its own zoom and pan, and a
      // pointerdown taken for a pan here would eat the drag that draws.
      // Dropping the ref detaches the wheel listener with it.
      imagePanelProps={drawMode ? undefined : {
        ref: attachImagePanel,
        style: {
          cursor: zoom > 1 ? (isPanning ? "grabbing" : "grab") : "default",
        },
        onPointerDown: (e) => {
          if (zoom <= 1) return;
          // Stop the browser's native image drag-and-drop, which
          // otherwise swallows the pointerup and leaves the pan
          // stuck "held" after release.
          e.preventDefault();
          panStartRef.current = {
            x: e.clientX,
            y: e.clientY,
            panX: pan.x,
            panY: pan.y,
          };
          setIsPanning(true);
        },
        onDoubleClick: () => {
          setZoom(1);
          setPan({ x: 0, y: 0 });
        },
      }}
      image={
        drawMode && fileData ? (
          // The Files viewer's drawing surface, in this same frame. It
          // saves the box on release, turns draw mode off through
          // `onDrawModeChange`, and hands the new id to the picker.
          <AnnotationCanvas
            file={fileData}
            // The frame this card shows: on a clip a drawn box is saved on
            // that frame, not on the cover.
            frameNumber={stillFrame}
            detectionThreshold={detectionThreshold}
            selectedDetectionId={null}
            onSelectDetection={() => {}}
            drawMode
            onDrawModeChange={setDrawMode}
            // A drawn box cannot be undone, so it starts a fresh history:
            // Cmd+Z must never reach past it to an older action.
            onMutated={() => {
              undo.clear();
              onActionComplete("change");
            }}
            onCreated={setDrawnId}
            boxesHidden={boxesHidden}
            showAllBoxes={false}
            imageFilter={imageFilter}
          />
        ) : (
            <div
              className="relative inline-flex"
              style={{
                transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                transformOrigin: "center center",
              }}
            >
              {imageFailed ? (
                // The file is gone from disk (a moved / disconnected
                // deployment folder). Without this the browser drew its
                // own broken-image glyph with the alt text on black, and
                // the box overlay below drew against a zero-sized image.
                <div className="flex flex-col items-center justify-center gap-3 px-16 py-24">
                  <ImageOff className="h-10 w-10 text-neutral-400" />
                  <p className="text-sm text-neutral-400">
                    {t("viewer.image.missing", "This picture can't be found on disk")}
                  </p>
                </div>
              ) : !fileData ? (
                // The still to show depends on the file's tracks
                // (`stillFrameFor`), so nothing is drawn until the file has
                // loaded. Drawing early showed the best frame, without any
                // box, and then swapped to the right frame: the wrong
                // picture for as long as a big video takes to arrive.
                <div className="px-16 py-24 text-white/50">{t("common.loading", "Loading...")}</div>
              ) : (
                <img
                  src={stillSrc}
                  alt={t("viewer.image.alt", "Source image")}
                  draggable={false}
                  className="max-w-full max-h-full object-contain"
                  style={imageFilter ? { filter: imageFilter } : undefined}
                  onLoad={() => setLoadedSrc(stillSrc)}
                  onError={() => {
                    setImageFailed(true);
                    reportMissingMedia(detection.deployment_id);
                  }}
                />
              )}
              {fileData && stillLoading && !imageFailed && fileData.file_type === "video" && (
                <FrameWait key={stillSrc} />
              )}
              {!imageFailed && !boxesHidden && fullDetection && fullDetection.bbox_x !== null && (() => {
                // Box-less observations carry no bbox and never reach
                // this modal (the Observations grid excludes them), but
                // the type system can't see that — the guard above keeps
                // the canvas math typesafe.
                const s = Math.max(imgW, imgH) / 1000;
                const pill = computePillLayout(fullDetection);
                const bx = fullDetection.bbox_x * imgW;
                const by = (fullDetection.bbox_y ?? 0) * imgH;
                const bw = (fullDetection.bbox_width ?? 0) * imgW;
                const bh = (fullDetection.bbox_height ?? 0) * imgH;
                const { x: pillX, y: pillY } = placePill(
                  { x: bx, y: by, width: bw, height: bh },
                  { width: pill.pillWidth * s, height: pill.pillHeight * s },
                  { width: imgW, height: imgH },
                );
                const spotlightPath =
                  // eslint-disable-next-line i18next/no-literal-string -- an SVG path
                  `M0,0H${imgW}V${imgH}H0Z` +
                  svgRoundedRectPath(bx, by, bw, bh, BBOX_CORNER_RADIUS * s);
                // The file's other visible boxes. A photo must never
                // lie: with only the focused box drawn, a second animal
                // in the dim area read as "the AI missed it", which it
                // never had (this modal shows one detection's context,
                // not the file's verification). Each gets the same box
                // and pill as the focused one, so a box you just drew
                // and named in the Files viewer comes back saying what
                // it is. Drawn BEFORE the dim overlay, so the spotlight
                // itself mutes them and the focused box stays the
                // accent. Same rule as the Files viewer: every rendered
                // photo shows every visible box.
                const otherBoxes = (
                  fileData ? frameBoxes(fileData, detectionThreshold, stillFrame) : []
                ).filter((d) => d.id !== fullDetection.id);
                const trail = fullDetection.track_id
                  ? trackPath(fileData?.detections ?? [], fullDetection.track_id)
                  : [];

                return (
                  <svg
                    className="absolute inset-0 w-full h-full pointer-events-none"
                    viewBox={`0 0 ${imgW} ${imgH}`}
                    preserveAspectRatio="xMidYMid meet"
                  >
                    {otherBoxes.map((d) => {
                      const box = {
                        x: d.bbox_x * imgW,
                        y: d.bbox_y * imgH,
                        width: d.bbox_width * imgW,
                        height: d.bbox_height * imgH,
                      };
                      const p = computePillLayout(d);
                      const at = placePill(
                        box,
                        { width: p.pillWidth * s, height: p.pillHeight * s },
                        { width: imgW, height: imgH },
                      );
                      return (
                        <g key={d.id}>
                          <rect
                            x={box.x} y={box.y}
                            width={box.width} height={box.height}
                            rx={BBOX_CORNER_RADIUS * s}
                            fill="none"
                            stroke={getDetectionColor(d)}
                            strokeWidth={BBOX_STROKE_WIDTH * s}
                            opacity={BBOX_OPACITY}
                          />
                          <BoxPill pill={p} x={at.x} y={at.y} s={s} />
                        </g>
                      );
                    })}
                    {/* Spotlight dim overlay */}
                    <path fillRule="evenodd" d={spotlightPath} fill={DIM_FILL} />
                    {/* The animal's path through the clip: its box centres
                        over the track, joined, the card's own frame marked.
                        Only a tracked box has one. */}
                    {trail.length > 1 && (
                      <g data-testid="track-trail" opacity={0.9}>
                        <polyline
                          points={trail.map((pt) => `${pt.x * imgW},${pt.y * imgH}`).join(" ")}
                          fill="none"
                          stroke={pill.color}
                          strokeWidth={BBOX_STROKE_WIDTH * s * 0.75}
                          strokeDasharray={`${4 * s} ${4 * s}`}
                        />
                        {trail.map((pt) => (
                          <circle
                            key={pt.frame}
                            cx={pt.x * imgW}
                            cy={pt.y * imgH}
                            r={(pt.frame === fullDetection.frame_number ? 5 : 2.5) * s}
                            fill={pill.color}
                            stroke={pt.frame === fullDetection.frame_number ? "white" : "none"}
                            strokeWidth={s}
                          />
                        ))}
                      </g>
                    )}

                    {/* Rounded bbox */}
                    <rect
                      x={bx} y={by} width={bw} height={bh}
                      rx={BBOX_CORNER_RADIUS * s}
                      fill="none"
                      stroke={pill.color}
                      strokeWidth={BBOX_STROKE_WIDTH * s}
                      opacity={BBOX_OPACITY}
                    />

                    {/* Pill label */}
                    <BoxPill pill={pill} x={pillX} y={pillY} s={s} />
                  </svg>
                );
              })()}
            </div>
        )
      }
      details={
        <>

            {/* Card: Image metadata */}
              {fileData && (
                <PictureCard
                  filePath={fileData.file_path}
                  fileType={fileData.file_type}
                  capturedAt={detection.captured_at_local}
                  place={detection.site_name}
                >
                    {/* Where in the clip this animal was: a span, not a
                        frame number squeezed onto the name's line. */}
                    {fullDetection?.track_id && (() => {
                      const track = fileData.tracks.find((candidate) => candidate.id === fullDetection.track_id);
                      if (!track) return null;
                      // The bar's holes, as the timeline draws them.
                      const tracked = fileData.detections.filter((d) => d.track_id);
                      const step = samplingStep(tracked.map((d) => d.frame_number!));
                      const half = Math.max(step, 1) / 2;
                      const own = tracked.filter((d) => d.track_id === track.id);
                      return (
                        <TrackSpan
                          track={track}
                          frameRate={fileData.frame_rate}
                          durationSeconds={fileData.duration_seconds}
                          color={getDetectionColor(fullDetection)}
                          bar={{
                            start: track.start_frame - half,
                            end: track.end_frame + half,
                            gaps: trackGaps(own.map((d) => d.frame_number!), step),
                          }}
                        />
                      );
                    })()}
                    {detection.similarity != null && (
                      <div>
                        {t("viewer.detection.similarity", "Similarity: {{percent}}", {
                          percent: detection.similarity.toLocaleString(formatLocale(), {
                            style: "percent",
                            minimumFractionDigits: 1,
                            maximumFractionDigits: 1,
                          }),
                        })}
                      </div>
                    )}
                    {detection.distance_to_centroid != null &&
                      detection.distance_to_centroid !== Infinity && (
                        <div>
                          {t("viewer.detection.centroid", "Distance to centroid: {{distance}}", {
                            distance: formatDecimals(detection.distance_to_centroid, 3),
                          })}
                        </div>
                      )}
                </PictureCard>
              )}

              {/* Everything you can do to this detection, in one card as
                  in the Files viewer, with its icons and keys, so the two
                  viewers feel the same. The scope line says what differs:
                  here the buttons act on the highlighted box only; the
                  Files viewer acts on every box of the file. */}
              <DetailCard title={t("viewer.action.title", "Actions")}>
                <p className="mb-2 text-xs text-muted-foreground" data-testid="action-scope">
                  <Trans
                    i18nKey="viewer.detection.scope"
                    defaults="Acting on the highlighted box only. Open the file in <files>files view</files> to act on every box."
                    components={{
                      files: (
                        <button
                          type="button"
                          onClick={openInFiles}
                          title={t("viewer.detection.openFile", "See the whole file with every box, and verify the file itself")}
                          className="underline underline-offset-2 hover:no-underline"
                        />
                      ),
                    }}
                  />
                </p>
                <div className="space-y-1.5">
                  {/* The one action about the photo rather than this box:
                      an animal the detector missed gets its box here. First,
                      so it reads apart from the verdict buttons; Verify
                      stays last. */}
                  <Button
                    variant="outline"
                    size="sm"
                    className="w-full justify-center"
                    onClick={() => setDrawMode((v) => !v)}
                    disabled={!fileData}
                    title={t("viewer.draw.titleMissed", "Drag a box around an animal the AI missed, then name it (D)")}
                  >
                    <SquareDashed className="h-4 w-4 mr-1" />
                    {drawMode ? t("viewer.draw.stop", "Stop drawing") : t("viewer.draw.start", "Draw a box")}
                    <Kbd>
                      D
                    </Kbd>
                  </Button>

                  {/* Not a verdict either: it leaves this window for the
                      crops that look most like this one. */}
                  {onFindSimilar && (
                    <Button
                      variant="outline"
                      size="sm"
                      className="w-full justify-center"
                      onClick={() => onFindSimilar(detection)}
                      title={t("viewer.similar.title", "Show the crops that look most like this one, to check them together")}
                    >
                      <ScanSearch className="h-4 w-4 mr-1" />
                      {t("viewer.similar.button", "Find similar")}
                    </Button>
                  )}

                  {detection.neighbor_top_label &&
                    detection.neighbor_top_label !== detection.label && (
                      <Button
                        variant="outline"
                        size="sm"
                        className="w-full justify-center"
                        disabled={relabelMutation.isPending}
                        onClick={() =>
                          relabelMutation.mutate({
                            label: detection.neighbor_top_label!,
                            category: detection.category,
                          })
                        }
                      >
                        <Tag className="h-4 w-4 mr-1" />
                        {t("viewer.action.accept", "Accept “{{name}}”", {
                          name: suggestedName,
                        })}
                        <Kbd>
                          A
                        </Kbd>
                      </Button>
                    )}

                  <Button
                    variant="outline"
                    size="sm"
                    className="w-full justify-center"
                    onClick={openCropPicker}
                  >
                    <Tag className="h-4 w-4 mr-1" />
                    {t("viewer.action.relabel", "Relabel")}
                    <Kbd>
                      R
                    </Kbd>
                  </Button>
                  {/* Hidden LabelPicker. The Relabel button above is the
                      visible trigger; this picker's own trigger is taken
                      out of the flow with absolute+zero-size so it doesn't
                      steal a `space-y-2` slot. The popup dialog is portaled
                      by Radix, so the wrapper position doesn't constrain it. */}
                  <div
                    aria-hidden="true"
                    className="absolute h-0 w-0 overflow-hidden pointer-events-none"
                  >
                    <LabelPicker
                      // One picker, two targets: this crop (R, Relabel), or
                      // the box just drawn, which has no label to show yet.
                      // Closing it without a choice leaves a drawn box on
                      // the detector's primary class, as the Files viewer does.
                      value={drawnId ? null : detection.label}
                      displayName={drawnId ? null : detection.scientific_name}
                      onSelect={(option) => {
                        if (drawnId) {
                          nameDrawnBox(drawnId, option);
                          return;
                        }
                        relabelMutation.mutate({
                          label: option.label,
                          category: option.category,
                        });
                      }}
                      options={labelOptions}
                      isLoading={labelOptionsLoading}
                      forceOpen={forceOpenPicker || !!drawnId}
                      onOpenChange={(open) => {
                        if (!open) {
                          setForceOpenPicker(false);
                          setDrawnId(null);
                        }
                      }}
                      projectId={projectId}
                    />
                  </div>

                  {/* The saved labels, the same number-key slots as the
                      grids and the Files viewer. */}
                  <QuickLabelButtons
                    projectId={projectId}
                    labelOptions={labelOptions}
                    labelOptionsLoading={labelOptionsLoading}
                    applyTitle={(label) =>
                      t("viewer.relabelTo.detection", "Relabel this detection to {{label}} and verify", { label })
                    }
                    disabled={relabelMutation.isPending}
                    onApply={(option) =>
                      relabelMutation.mutate({ label: option.label, category: option.category })
                    }
                  />

                  <Button
                    variant="outline"
                    size="sm"
                    className="w-full justify-center"
                    onClick={() => markFalseMutation.mutate()}
                    disabled={markFalseMutation.isPending}
                  >
                    <Ban className="h-4 w-4 mr-1" />
                    {t("viewer.action.markFalse", "Mark false")}
                    <Kbd>
                      X
                    </Kbd>
                  </Button>

                  <Button
                    variant="outline"
                    size="sm"
                    className="w-full justify-center"
                    onClick={() => markUnknownMutation.mutate()}
                    disabled={markUnknownMutation.isPending}
                    title={t("viewer.detection.unknownTitle", "Mark as an unidentifiable animal and verify")}
                  >
                    <CircleHelp className="h-4 w-4 mr-1" />
                    {t("viewer.detection.unknown", "Unknown")}
                    <Kbd>
                      U
                    </Kbd>
                  </Button>
                </div>
              </DetailCard>

              {/* Sequence context: the sequence's other frames, so a close-up
                  crop can be read in sequence. Hover-only — nothing is
                  opened, so the big image on the left always stays on the
                  crop being verified. */}
              {sequenceFiles.length > 1 && (
                <ContextCard
                  title={t("viewer.context.sequence", "Sequence context")}
                  caption={t("viewer.context.sequenceCaption", "Other frames in this sequence")}
                  columns={4}
                  items={sequenceFiles.map((file) => {
                    const isCurrent = file.id === detection.file_id;
                    const time = formatCameraTime(file.captured_at_local, {
                      hour: "2-digit",
                      minute: "2-digit",
                      second: "2-digit",
                    });
                    return {
                      key: file.id,
                      borderClassName: isCurrent
                        ? "border-primary"
                        : "border-transparent",
                      tile: (
                        <>
                          <FrameThumbnail
                            fileId={file.id}
                            file={file}
                            detectionThreshold={detectionThreshold}
                            imageFilter={imageFilter}
                          />
                          {file.file_type === "video" && (
                            <span className="pointer-events-none absolute bottom-0.5 left-0.5 flex items-center justify-center rounded-full bg-black/60 p-0.5">
                              <Play className="h-2.5 w-2.5 fill-white text-white" />
                            </span>
                          )}
                        </>
                      ),
                      preview: (
                        <>
                          <div className="relative aspect-[4/3] w-full overflow-hidden rounded">
                            <FrameThumbnail
                              fileId={file.id}
                              file={file}
                              detectionThreshold={detectionThreshold}
                              imageFilter={imageFilter}
                            />
                          </div>
                          <p className="mt-1.5 px-0.5 text-[11px] text-muted-foreground">
                            {isCurrent
                              ? t("viewer.context.current", "{{time}} · the crop you're verifying", { time })
                              : time}
                          </p>
                        </>
                      ),
                    };
                  })}
                />
              )}

              {/* Similarity context: the crop's look-alike neighbours,
                  mirroring the Similarity sort. Meter shows how many
                  neighbours share the label; thumbnails enlarge on hover
                  like the Sequence context card. */}
              {neighborAgreement != null && (() => {
                const count = Math.round(neighborAgreement * 10);
                const pct = neighborAgreement * 100;
                const hasSuggestion =
                  detection.neighbor_top_label &&
                  detection.neighbor_top_label !== detection.label;
                const header = (
                  <>
                    {/* Calm confidence meter: a single teal fill over a
                        muted track. Disagreement is just the unfilled
                        remainder, not a red "wrong" signal. */}
                    <div className="relative h-3 w-full overflow-hidden rounded-full bg-muted-foreground/15">
                      <div style={{ width: `${pct}%`, backgroundColor: "var(--primary-ink)" }} className="h-full transition-all duration-500 ease-out" />
                    </div>
                    <p className="text-xs text-muted-foreground text-center">
                      {t("viewer.context.agreement", {
                        count,
                        defaultValue_one: "{{count}} of 10 similar crops share this label",
                        defaultValue_other: "{{count}} of 10 similar crops share this label",
                      })}
                    </p>
                    {hasSuggestion && (
                      <p className="text-sm text-muted-foreground">
                        <Trans
                          i18nKey="viewer.context.suggestion"
                          defaults="Most look like: <name/>"
                          components={{
                            name: (
                              <span className="font-semibold capitalize text-foreground">
                                {suggestedName}
                              </span>
                            ),
                          }}
                        />
                      </p>
                    )}
                  </>
                );
                const items = (neighborsData?.results ?? [])
                  .filter((n) => n.detection_id !== detection.detection_id)
                  .slice(0, 10)
                  .map((n) => {
                    const agrees = n.label === detection.label;
                    const crop = (
                      <img
                        src={`${API_BASE_URL}${n.crop_url}`}
                        alt={getDetectionDisplayName(n)}
                        className="h-full w-full object-cover"
                        style={imageFilter ? { filter: imageFilter } : undefined}
                      />
                    );
                    return {
                      key: n.detection_id,
                      borderClassName: agrees
                        ? "border-primary-ink"
                        : "border-muted-foreground/30",
                      tile: crop,
                      preview: (
                        <>
                          <div className="relative aspect-[4/3] w-full overflow-hidden rounded">
                            {crop}
                          </div>
                          {/* The crop's own label, with the class colour
                              as the label search shows it: a dot. Under
                              the picture, not over it, so nothing of a
                              tight crop is covered. */}
                          <p className="mt-1.5 flex items-center gap-1.5 px-0.5 text-xs capitalize">
                            <span
                              className="h-2 w-2 shrink-0 rounded-full"
                              style={{ backgroundColor: getDetectionColor(n) }}
                            />
                            {getDetectionDisplayName(n)}
                          </p>
                        </>
                      ),
                    };
                  });
                return (
                  <ContextCard
                    title={t("viewer.context.similarity", "Similarity context")}
                    caption={t("viewer.context.similarityCaption", "Similar-looking crops")}
                    columns={5}
                    header={header}
                    items={items}
                  />
                );
              })()}
        </>
      }
      // Verify alone stays pinned, as in the Files viewer: the primary
      // action in a fixed spot. The rest is the Actions card above.
      actions={
        <>
              <Button
                className="w-full justify-center"
                size="sm"
                onClick={
                  detection.verified
                    ? () => verifyMutation.mutate()
                    : handleVerifyAndAdvance
                }
                disabled={verifyMutation.isPending}
                variant={detection.verified ? "outline" : "default"}
              >
                {detection.verified ? (
                  <CircleMinus className="h-4 w-4 mr-1 shrink-0" />
                ) : (
                  <Check className="h-4 w-4 mr-1 shrink-0" />
                )}
                {/* `whitespace-pre`: a flex box drops the space between
                    the verb and the name otherwise. */}
                <span className="flex min-w-0 whitespace-pre">
                  {detection.verified ? (
                    <Trans
                      i18nKey="viewer.detection.unverify"
                      defaults="Unverify <name/>"
                      components={{ name: quotedName }}
                    />
                  ) : (
                    <Trans
                      i18nKey="viewer.detection.verify"
                      defaults="Verify <name/>"
                      components={{ name: quotedName }}
                    />
                  )}
                </span>
                {!detection.verified && (
                  <Kbd onPrimary>
                    ⏎
                  </Kbd>
                )}
              </Button>
        </>
      }
    />
  );
}
